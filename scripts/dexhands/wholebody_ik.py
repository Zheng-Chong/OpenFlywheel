"""Standardized 10-DoF single-arm & 17-DoF dual-arm Whole-Body IK and Object-Centric Bimanual Coordinator.

Eliminates hand-tuned ``(waist_yaw, waist_pitch, lift, yaw_place)`` heuristics across G1-D + dexterous-hand
experts (``wuji_hand2_1``, ``wuji_hand2_2``, ``sharpa_wave``, ``sharpa_wave_w01_se``, ``inspire_rh56dftp``) by
solving the coupled URDF chain from robot base through ``LZ_mt/LZ_it`` (coupled lift column), ``Yaw_Joint``
(waist pitch), ``torso_Joint`` (waist yaw), and 7-DoF arms in one bounded active-set Gauss-Newton / QP loop.

Mandatory safety invariants enforced automatically on every solve & online step:
  1. ``scripts/dexhands/human_limits.py`` physiological bounds (``intersect_arm_limits`` /
     ``apply_human_limits_by_name``).
  2. ``>= 25 mm`` 6-sphere arm+hand to torso/head/column clearance (``torso_repulsion_dq`` +
     ``project_arm_clear_of_torso``).
  3. Coupled G1-D prismatic lift mapping (``LZ_mt_Joint = LZ_it_Joint = 0.5 * lift`` -> 1:1 with ``lift_joint_state``).
  4. Optional axisymmetric ``free_z_yaw`` mode for upright bottles/cups/cans (frees world-+Z yaw within bounds so
     ``wrist_pitch`` and ``wrist_yaw`` never jam against anatomical limits during placement or high-carry).
  5. ``ObjectCentricDualArmCoordinator`` binding left & right hands via ``T_obj_to_left`` / ``T_obj_to_right`` to a
     single object SE(3) frame (with optional squeeze preload & live measured-object lag compliance).

Pure-CPU at import and runtime (zero ``isaacsim``, ``omni``, ``pxr``, or ``mujoco`` imports).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.dexhands import human_limits as hl
from scripts.dexhands.hand_registry import get_dexhand_spec, is_dexhand_gripper, resolve_robot_dir

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URDF = ROOT / "real2sim" / "robot" / "g1d_wuji_hand2_1" / "robot.urdf"

# Canonical G1-D static ShenZhen Lab root pose (env_cfg/robot/g1d_shenzhen_lab_*.yml)
DEFAULT_ROOT_POS = np.array([0.0, -0.82, 0.1115], dtype=np.float64)
DEFAULT_ROOT_ROT = Rotation.from_euler("z", 90.0, degrees=True)

# Whole-body torso joint bounds matching pour_beans_sharpa.WAIST_LIMITS & G1-D URDF
DEFAULT_LIFT_BOUNDS = (0.000, 0.410)  # m total lift = LZ_mt + LZ_it (each in [0, 0.21])
DEFAULT_WAIST_YAW_BOUNDS = (-0.65, 0.65)  # rad ergonomic torso_Joint operating band (hardware +-2.65)
DEFAULT_WAIST_PITCH_BOUNDS = (-0.03, 0.55)  # rad ergonomic Yaw_Joint forward bend band (hardware [-0.043, 1.0])

ARM_JOINT_ORDER: tuple[str, ...] = (
    "shoulder_pitch_joint",
    "shoulder_roll_joint",
    "shoulder_yaw_joint",
    "elbow_joint",
    "wrist_roll_joint",
    "wrist_pitch_joint",
    "wrist_yaw_joint",
)


def _tf_matrix(xyz: Sequence[float] | np.ndarray, rpy: Sequence[float] | np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    if np.any(np.asarray(rpy, dtype=np.float64) != 0.0):
        mat[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    mat[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return mat


def _as_rotation(rot: Rotation | Sequence[float] | np.ndarray) -> Rotation:
    if isinstance(rot, Rotation):
        return rot
    arr = np.asarray(rot, dtype=np.float64)
    if arr.shape == (3, 3):
        return Rotation.from_matrix(arr)
    if arr.shape == (4,):
        # OpenFlywheel / RoboDojo convention: quaternion wxyz -> scipy xyzw
        w, x, y, z = float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
        return Rotation.from_quat([x, y, z, w])
    raise ValueError(f"Expected Rotation, (3,3) matrix, or (4,) wxyz quaternion, got shape {arr.shape}")


def pose_to_matrix(pos: Sequence[float] | np.ndarray, rot: Rotation | Sequence[float] | np.ndarray) -> np.ndarray:
    """Pack ``(pos, rot)`` into a 4x4 homogeneous SE(3) matrix."""
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = _as_rotation(rot).as_matrix()
    mat[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    return mat


def matrix_to_pose(mat: np.ndarray) -> tuple[np.ndarray, Rotation]:
    """Unpack a 4x4 homogeneous SE(3) matrix into ``(pos, Rotation)``."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"Expected (4, 4) transform matrix, got {arr.shape}")
    return arr[:3, 3].copy(), Rotation.from_matrix(arr[:3, :3])


@dataclass(frozen=True)
class _URDFStep:
    name: str
    origin: np.ndarray  # (4, 4)
    axis: np.ndarray | None  # (3,) unit axis for moving joint, None for fixed
    prismatic: bool
    child_link: str


@dataclass(frozen=True)
class WholeBodySingleArmSolution:
    """Result of a 10-DoF ``(lift, waist_yaw, waist_pitch, q_arm7)`` whole-body IK solve."""

    ok: bool
    side: str
    q_arm: np.ndarray  # (7,) rad
    waist: np.ndarray  # (2,) [waist_yaw, waist_pitch] rad
    lift: float  # scalar m (LZ_mt + LZ_it)
    pos_err_m: float
    rot_err_deg: float
    tilt_err_deg: float
    torso_clearance_m: float
    min_joint_margin_rad: float
    ee_pos_w: np.ndarray  # (3,) world grasp point (ee + R @ reach)
    ee_rot_w: Rotation
    iterations: int


@dataclass(frozen=True)
class WholeBodyDualArmSolution:
    """Result of a 17-DoF ``(lift, waist_yaw, waist_pitch, q_left7, q_right7)`` shared-torso solve."""

    ok: bool
    q_left: np.ndarray  # (7,) rad
    q_right: np.ndarray  # (7,) rad
    waist: np.ndarray  # (2,) [waist_yaw, waist_pitch] rad
    lift: float  # scalar m
    left_pos_err_m: float
    right_pos_err_m: float
    left_rot_err_deg: float
    right_rot_err_deg: float
    min_torso_clearance_m: float
    iterations: int


class WholeBodyIKSolver:
    """Coupled 10-DoF (single-arm) & 17-DoF (dual-arm) URDF Whole-Body IK for G1-D dexterous embodiments.

    Vector ordering:
      - 10-DoF single-arm: ``x = [lift, waist_yaw, waist_pitch, q0..q6]``
      - 17-DoF dual-arm:   ``x = [lift, waist_yaw, waist_pitch, qL0..qL6, qR0..qR6]``
    Note that ``waist`` returned to OpenFlywheel controllers is always ``[waist_yaw, waist_pitch]``
    matching ``body_state['waist_joint_state']`` (``torso_Joint``, ``Yaw_Joint``).
    """

    def __init__(
        self,
        hand_or_robot: str = "wuji_hand2_1",
        *,
        urdf_path: Path | str | None = None,
        ee_frames: Mapping[str, str] | None = None,
        root_pos_w: Sequence[float] | np.ndarray = DEFAULT_ROOT_POS,
        root_rot_w: Rotation | Sequence[float] | np.ndarray = DEFAULT_ROOT_ROT,
        lift_bounds: tuple[float, float] = DEFAULT_LIFT_BOUNDS,
        waist_yaw_bounds: tuple[float, float] = DEFAULT_WAIST_YAW_BOUNDS,
        waist_pitch_bounds: tuple[float, float] = DEFAULT_WAIST_PITCH_BOUNDS,
        arm_margin_rad: float = 0.02,
        human_profile: str | None = None,
    ) -> None:
        self.human_profile = human_profile
        self.arm_margin_rad = float(arm_margin_rad)

        if urdf_path is not None:
            resolved_urdf = Path(urdf_path)
        elif is_dexhand_gripper(hand_or_robot):
            spec = get_dexhand_spec(hand_or_robot)
            resolved_urdf = spec.urdf_path
            if ee_frames is None:
                ee_frames = dict(spec.ee_frames)
        else:
            rdir = resolve_robot_dir(hand_or_robot)
            resolved_urdf = rdir / "robot.urdf" if (rdir / "robot.urdf").is_file() else DEFAULT_URDF

        if ee_frames is None:
            if is_dexhand_gripper(hand_or_robot):
                ee_frames = dict(get_dexhand_spec(hand_or_robot).ee_frames)
            else:
                ee_frames = {"left": "l_mount", "right": "r_mount"}

        self.urdf_path = resolved_urdf
        self.ee_frames = {"left": str(ee_frames["left"]), "right": str(ee_frames["right"])}
        self.root_pos_w = np.asarray(root_pos_w, dtype=np.float64).reshape(3).copy()
        self.root_rot_w = _as_rotation(root_rot_w)

        xml_root = ET.parse(self.urdf_path).getroot()
        joints_by_child: dict[str, ET.Element] = {}
        hw_limits_by_name: dict[str, tuple[float, float]] = {}
        for j in xml_root.findall("joint"):
            child_el = j.find("child")
            if child_el is None:
                continue
            cname = child_el.attrib["link"]
            joints_by_child[cname] = j
            lim_el = j.find("limit")
            if lim_el is not None:
                hw_limits_by_name[j.attrib["name"]] = (
                    float(lim_el.attrib.get("lower", -3.14159)),
                    float(lim_el.attrib.get("upper", 3.14159)),
                )

        # Build base->torso chain (up to torso_link, skipping mobile base_x/y/yaw joints which live in root_pos/rot)
        self._torso_steps = self._trace_chain(joints_by_child, tip="torso_link", base=None)
        self._arm_steps: dict[str, tuple[_URDFStep, ...]] = {}
        self.arm_joint_names: dict[str, tuple[str, ...]] = {}
        self.arm_hw_limits: dict[str, np.ndarray] = {}
        self.arm_limits: dict[str, np.ndarray] = {}

        for side in ("left", "right"):
            steps = self._trace_chain(joints_by_child, tip=self.ee_frames[side], base="torso_link")
            self._arm_steps[side] = steps
            jnames = tuple(s.name for s in steps if s.axis is not None)
            if len(jnames) != 7:
                raise RuntimeError(f"Expected 7 moving arm joints on {side} arm, got {len(jnames)}: {jnames}")
            self.arm_joint_names[side] = jnames
            hw = np.array([hw_limits_by_name.get(n, (-3.14, 3.14)) for n in jnames], dtype=np.float64)
            self.arm_hw_limits[side] = hw
            self.arm_limits[side] = hl.intersect_arm_limits(
                hw,
                joint_names=jnames,
                side=side,
                margin=self.arm_margin_rad,
                profile=self.human_profile,
            )

        # Intersect requested torso bounds with URDF hardware limits
        mt_hi = hw_limits_by_name.get("LZ_mt_Joint", (0.0, 0.21))[1]
        it_hi = hw_limits_by_name.get("LZ_it_Joint", (0.0, 0.21))[1]
        wy_hw = hw_limits_by_name.get("torso_Joint", (-2.65, 2.65))
        wp_hw = hw_limits_by_name.get("Yaw_Joint", (-0.043, 1.00))

        self.lift_bounds = (
            max(0.0, float(lift_bounds[0])),
            min(float(mt_hi + it_hi), float(lift_bounds[1])),
        )
        self.waist_yaw_bounds = (
            max(float(wy_hw[0]), float(waist_yaw_bounds[0])),
            min(float(wy_hw[1]), float(waist_yaw_bounds[1])),
        )
        self.waist_pitch_bounds = (
            max(float(wp_hw[0]), float(waist_pitch_bounds[0])),
            min(float(wp_hw[1]), float(waist_pitch_bounds[1])),
        )

    @staticmethod
    def _trace_chain(
        joints_by_child: Mapping[str, ET.Element],
        *,
        tip: str,
        base: str | None,
    ) -> tuple[_URDFStep, ...]:
        raw: list[ET.Element] = []
        cur = tip
        while cur in joints_by_child and cur != base:
            j = joints_by_child[cur]
            raw.append(j)
            par_el = j.find("parent")
            if par_el is None:
                break
            cur = par_el.attrib["link"]
        if base is not None and cur != base:
            raise ValueError(f"Could not trace URDF chain from {base!r} to {tip!r} (stopped at {cur!r})")

        steps: list[_URDFStep] = []
        for j in reversed(raw):
            jname = j.attrib["name"]
            # Mobile planar base DOFs are absorbed into live (root_pos_w, root_rot_w)
            if jname in ("base_x_joint", "base_y_joint", "base_yaw_joint"):
                continue
            orig_el = j.find("origin")
            xyz = (
                np.fromstring(orig_el.attrib.get("xyz", "0 0 0"), sep=" ", dtype=np.float64)
                if orig_el is not None
                else np.zeros(3, dtype=np.float64)
            )
            rpy = (
                np.fromstring(orig_el.attrib.get("rpy", "0 0 0"), sep=" ", dtype=np.float64)
                if orig_el is not None
                else np.zeros(3, dtype=np.float64)
            )
            jtype = j.attrib.get("type", "fixed")
            moving = jtype in ("revolute", "prismatic", "continuous")
            ax_el = j.find("axis")
            axis = None
            if moving:
                raw_ax = (
                    np.fromstring(ax_el.attrib.get("xyz", "0 0 1"), sep=" ", dtype=np.float64)
                    if ax_el is not None
                    else np.array([0.0, 0.0, 1.0], dtype=np.float64)
                )
                nrm = float(np.linalg.norm(raw_ax))
                axis = raw_ax / max(nrm, 1e-12)
            steps.append(
                _URDFStep(
                    name=jname,
                    origin=_tf_matrix(xyz, rpy),
                    axis=axis,
                    prismatic=(jtype == "prismatic"),
                    child_link=j.find("child").attrib["link"],
                )
            )
        return tuple(steps)

    def set_base_pose(
        self,
        root_pos_w: Sequence[float] | np.ndarray,
        root_rot_w: Rotation | Sequence[float] | np.ndarray | None = None,
        *,
        base_yaw_rad: float | None = None,
    ) -> None:
        """Update robot root world pose (e.g. after mobile-base docking or static base DR)."""
        self.root_pos_w = np.asarray(root_pos_w, dtype=np.float64).reshape(3).copy()
        if base_yaw_rad is not None:
            self.root_rot_w = Rotation.from_euler("z", 0.5 * math.pi + float(base_yaw_rad))
        elif root_rot_w is not None:
            self.root_rot_w = _as_rotation(root_rot_w)

    def refresh_human_limits(self) -> None:
        """Recompute arm joint bounds (useful if ``OFW_HUMAN_LIMITS`` profile changes in tests)."""
        for side in ("left", "right"):
            self.arm_limits[side] = hl.intersect_arm_limits(
                self.arm_hw_limits[side],
                joint_names=self.arm_joint_names[side],
                side=side,
                margin=self.arm_margin_rad,
                profile=self.human_profile,
            )

    def _torso_fk_and_axes(
        self,
        lift: float,
        waist_yaw: float,
        waist_pitch: float,
    ) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """Compute ``T_torso_w`` plus exact prismatic/revolute joint axes for ``(lift, wy, wp)``."""
        t = pose_to_matrix(self.root_pos_w, self.root_rot_w)
        lift_dp = np.zeros(3, dtype=np.float64)
        wy_joint = (np.zeros(3, dtype=np.float64), np.array([0.0, 0.0, 1.0], dtype=np.float64))
        wp_joint = (np.zeros(3, dtype=np.float64), np.array([0.0, 1.0, 0.0], dtype=np.float64))

        for step in self._torso_steps:
            t = t @ step.origin
            if step.axis is None:
                continue
            w_axis = t[:3, :3] @ step.axis
            w_pos = t[:3, 3].copy()
            if step.name in ("LZ_mt_Joint", "LZ_it_Joint"):
                # Coupled lift column: each stage moves 0.5 * lift
                lift_dp = lift_dp + 0.5 * w_axis
                m = np.eye(4, dtype=np.float64)
                m[:3, 3] = step.axis * (0.5 * float(lift))
                t = t @ m
            elif step.name == "Yaw_Joint":
                wp_joint = (w_pos, w_axis)
                m = np.eye(4, dtype=np.float64)
                m[:3, :3] = Rotation.from_rotvec(step.axis * float(waist_pitch)).as_matrix()
                t = t @ m
            elif step.name == "torso_Joint":
                wy_joint = (w_pos, w_axis)
                m = np.eye(4, dtype=np.float64)
                m[:3, :3] = Rotation.from_rotvec(step.axis * float(waist_yaw)).as_matrix()
                t = t @ m
        return t, lift_dp, wy_joint, wp_joint

    def fk_arm(
        self,
        side: str,
        q_arm: Sequence[float] | np.ndarray,
        *,
        waist: Sequence[float] | np.ndarray = (0.0, 0.0),
        lift: float = 0.070,
        reach: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    ) -> tuple[np.ndarray, Rotation, np.ndarray]:
        """Forward kinematics for ``side`` returning ``(grasp_pos_w, ee_rot_w, ee_pos_w)``."""
        jac, pg, rg, pe = self.jacobian_10dof(side, q_arm, waist=waist, lift=lift, reach=reach)
        del jac
        return pg, rg, pe

    def arm_keypoint_heights_w(
        self,
        side: str,
        q_arm: Sequence[float] | np.ndarray,
        *,
        waist: Sequence[float] | np.ndarray = (0.0, 0.0),
        lift: float = 0.070,
    ) -> dict[str, np.ndarray]:
        """Return world-frame 3D positions of shoulder, elbow, wrist, and flange for desk-clearance checks."""
        q = np.asarray(q_arm, dtype=np.float64).reshape(7)
        w = np.asarray(waist, dtype=np.float64).reshape(2)
        t, _, _, _ = self._torso_fk_and_axes(float(lift), float(w[0]), float(w[1]))
        pts: dict[str, np.ndarray] = {"torso": t[:3, 3].copy()}
        k = 0
        for step in self._arm_steps[side]:
            t = t @ step.origin
            if step.axis is not None:
                if k == 0:
                    pts["shoulder"] = t[:3, 3].copy()
                elif k == 3:
                    pts["elbow"] = t[:3, 3].copy()
                elif k == 5:
                    pts["wrist"] = t[:3, 3].copy()
                m = np.eye(4, dtype=np.float64)
                if step.prismatic:
                    m[:3, 3] = step.axis * q[k]
                else:
                    m[:3, :3] = Rotation.from_rotvec(step.axis * q[k]).as_matrix()
                t = t @ m
                k += 1
        pts["ee"] = t[:3, 3].copy()
        return pts

    def jacobian_10dof(
        self,
        side: str,
        q_arm: Sequence[float] | np.ndarray,
        *,
        waist: Sequence[float] | np.ndarray = (0.0, 0.0),
        lift: float = 0.070,
        reach: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    ) -> tuple[np.ndarray, np.ndarray, Rotation, np.ndarray]:
        """Analytical (6, 10) world geometric Jacobian wrt ``[lift, waist_yaw, waist_pitch, q0..q6]``."""
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        q = np.asarray(q_arm, dtype=np.float64).reshape(7)
        w = np.asarray(waist, dtype=np.float64).reshape(2)
        r_local = np.asarray(reach, dtype=np.float64).reshape(3)

        t, lift_dp, (wy_pos, wy_ax), (wp_pos, wp_ax) = self._torso_fk_and_axes(float(lift), float(w[0]), float(w[1]))
        arm_origins: list[np.ndarray] = []
        arm_axes: list[np.ndarray] = []
        arm_prism: list[bool] = []
        k = 0
        for step in self._arm_steps[side]:
            t = t @ step.origin
            if step.axis is not None:
                arm_origins.append(t[:3, 3].copy())
                arm_axes.append(t[:3, :3] @ step.axis)
                arm_prism.append(step.prismatic)
                m = np.eye(4, dtype=np.float64)
                if step.prismatic:
                    m[:3, 3] = step.axis * q[k]
                else:
                    m[:3, :3] = Rotation.from_rotvec(step.axis * q[k]).as_matrix()
                t = t @ m
                k += 1

        ee_pos = t[:3, 3].copy()
        ee_rot = Rotation.from_matrix(t[:3, :3])
        grasp_pos = ee_pos + t[:3, :3] @ r_local

        jac = np.zeros((6, 10), dtype=np.float64)
        # Col 0: coupled lift prismatic
        jac[:3, 0] = lift_dp
        # Col 1: waist_yaw (torso_Joint)
        jac[:3, 1] = np.cross(wy_ax, grasp_pos - wy_pos)
        jac[3:, 1] = wy_ax
        # Col 2: waist_pitch (Yaw_Joint)
        jac[:3, 2] = np.cross(wp_ax, grasp_pos - wp_pos)
        jac[3:, 2] = wp_ax
        # Cols 3..9: 7-DoF arm
        for i in range(7):
            if arm_prism[i]:
                jac[:3, 3 + i] = arm_axes[i]
            else:
                jac[:3, 3 + i] = np.cross(arm_axes[i], grasp_pos - arm_origins[i])
                jac[3:, 3 + i] = arm_axes[i]
        return jac, grasp_pos, ee_rot, ee_pos

    def default_posture_10dof(self, side: str, mode: str = "natural") -> np.ndarray:
        """Return ergonomic 10-DoF posture target ``[lift, wy, wp, q0..q6]`` for nullspace regularization."""
        sgn = 1.0 if side == "left" else -1.0
        if mode == "place":
            q_pref = np.array([0.28, sgn * 0.32, -sgn * 0.16, 0.02, 0.0, -0.10, 0.0], dtype=np.float64)
            return np.r_[0.020, 0.0, 0.04, q_pref]
        if mode == "high_carry":
            q_pref = np.array([-0.32, sgn * 0.42, -sgn * 0.10, 0.12, 0.0, 0.0, 0.0], dtype=np.float64)
            return np.r_[0.150, 0.0, 0.04, q_pref]
        if mode == "inner":
            q_pref = np.array([-0.42, sgn * 0.34, -sgn * 0.20, 0.38, 0.0, 0.0, 0.0], dtype=np.float64)
            return np.r_[0.035, 0.0, 0.16, q_pref]
        q_pref = np.array([-0.35, sgn * 0.42, -sgn * 0.08, 0.25, 0.0, 0.0, 0.0], dtype=np.float64)
        return np.r_[0.040, 0.0, 0.14, q_pref]

    def bounds_10dof(
        self,
        side: str,
        *,
        lock_waist_yaw: bool = False,
        lock_waist_pitch: bool = False,
        lock_lift: bool = False,
        seed_waist: Sequence[float] = (0.0, 0.0),
        seed_lift: float = 0.070,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(lo, hi)`` 10D box bounds respecting ``human_limits.py`` and optional torso locks."""
        arm_lim = self.arm_limits[side]
        lf_lo, lf_hi = (float(seed_lift), float(seed_lift)) if lock_lift else self.lift_bounds
        wy_lo, wy_hi = (float(seed_waist[0]), float(seed_waist[0])) if lock_waist_yaw else self.waist_yaw_bounds
        wp_lo, wp_hi = (float(seed_waist[1]), float(seed_waist[1])) if lock_waist_pitch else self.waist_pitch_bounds
        lo = np.r_[lf_lo, wy_lo, wp_lo, arm_lim[:, 0]]
        hi = np.r_[lf_hi, wy_hi, wp_hi, arm_lim[:, 1]]
        return lo, hi

    def solve_single_arm(
        self,
        side: str,
        target_pos_w: Sequence[float] | np.ndarray,
        target_rot_w: Rotation | Sequence[float] | np.ndarray,
        *,
        reach: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        seed_q_arm: Sequence[float] | np.ndarray | None = None,
        seed_waist: Sequence[float] | np.ndarray = (0.0, 0.12),
        seed_lift: float = 0.040,
        mode: str = "natural",
        free_z_yaw: bool = False,
        object_up_in_ee: Sequence[float] | np.ndarray | None = None,
        lock_waist_yaw: bool = False,
        lock_waist_pitch: bool = False,
        lock_lift: bool = False,
        table_z: float | None = None,
        w_rot: float = 0.45,
        w_yaw_free: float = 0.035,
        torso_effort_scale: float = 2.2,
        max_iters: int = 80,
        pos_tol_m: float = 0.0015,
        rot_tol_deg: float = 0.8,
        multi_start: bool = True,
    ) -> WholeBodySingleArmSolution:
        """Solve coupled 10-DoF ``(lift, waist_yaw, waist_pitch, q_arm7)`` IK to convergence.

        When ``free_z_yaw=True`` (recommended for upright cylindrical bottles/cups/cans), rotation around
        world ``+Z`` is softly regularized (weight ``w_yaw_free``) while horizontal tilt ``(rx, ry)`` is
        enforced at full ``w_rot`` — allowing the solver to automatically co-optimize ``waist_yaw`` and
        hand approach/place yaw so ``wrist_pitch`` and ``wrist_yaw`` stay far from their anatomical stops.
        """
        pt = np.asarray(target_pos_w, dtype=np.float64).reshape(3)
        rt = _as_rotation(target_rot_w)
        r_loc = np.asarray(reach, dtype=np.float64).reshape(3)
        lo, hi = self.bounds_10dof(
            side,
            lock_waist_yaw=lock_waist_yaw,
            lock_waist_pitch=lock_waist_pitch,
            lock_lift=lock_lift,
            seed_waist=seed_waist,
            seed_lift=seed_lift,
        )
        x_pref = np.clip(self.default_posture_10dof(side, mode=mode), lo, hi)
        if seed_q_arm is None:
            x_seed0 = x_pref.copy()
            x_seed0[0] = float(np.clip(seed_lift, lo[0], hi[0]))
            x_seed0[1] = float(np.clip(seed_waist[0], lo[1], hi[1]))
            x_seed0[2] = float(np.clip(seed_waist[1], lo[2], hi[2]))
        else:
            x_seed0 = np.clip(
                np.r_[float(seed_lift), float(seed_waist[0]), float(seed_waist[1]), np.asarray(seed_q_arm, float)],
                lo,
                hi,
            )

        # Canonical bottle/object +Z axis expressed in ee frame at target_rot_w
        if object_up_in_ee is not None:
            up_ee = np.asarray(object_up_in_ee, dtype=np.float64).reshape(3)
            up_ee = up_ee / max(float(np.linalg.norm(up_ee)), 1e-12)
        else:
            up_ee = rt.inv().apply(np.array([0.0, 0.0, 1.0], dtype=np.float64))

        seeds: list[np.ndarray] = [x_seed0]
        if multi_start:
            sgn = 1.0 if side == "left" else -1.0
            # Branch B: upright-torso horizontal-forearm placement branch
            b_place = np.clip(
                np.r_[
                    max(lo[0], 0.01),
                    np.clip(1.6 * (sgn * -0.12 - pt[0]) * (-sgn), lo[1], hi[1]),
                    np.clip(0.02, lo[2], hi[2]),
                    [0.28, sgn * 0.32, -sgn * 0.18, 0.02, 0.0, -0.15, 0.0],
                ],
                lo,
                hi,
            )
            # Branch C: forward-reach positive-elbow branch
            b_reach = np.clip(
                np.r_[
                    np.clip(0.05, lo[0], hi[0]),
                    np.clip(0.0, lo[1], hi[1]),
                    np.clip(0.22, lo[2], hi[2]),
                    [-0.45, sgn * 0.45, -sgn * 0.10, 0.42, 0.0, 0.0, 0.0],
                ],
                lo,
                hi,
            )
            seeds.extend([b_place, b_reach])

        best_sol: WholeBodySingleArmSolution | None = None
        best_cost = float("inf")

        for idx_s, s_init in enumerate(seeds):
            sol = self._solve_10dof_from_seed(
                side=side,
                pt=pt,
                rt=rt,
                r_loc=r_loc,
                x0=s_init,
                x_pref=x_pref,
                lo=lo,
                hi=hi,
                up_ee=up_ee,
                free_z_yaw=free_z_yaw,
                table_z=table_z,
                w_rot=w_rot,
                w_yaw_free=w_yaw_free,
                torso_effort_scale=torso_effort_scale,
                max_iters=max_iters,
                pos_tol_m=pos_tol_m,
                rot_tol_deg=rot_tol_deg,
            )
            ang_metric = sol.tilt_err_deg if free_z_yaw else sol.rot_err_deg
            # Strongly reward feasibility + generous wrist_pitch/wrist_yaw limit margin + proximity to seed0
            dist_seed = float(np.linalg.norm(sol.q_arm - x_seed0[3:]))
            cost = (
                1000.0 * sol.pos_err_m
                + 4.0 * ang_metric
                + (0.0 if sol.ok else 50.0)
                - 1.8 * min(sol.min_joint_margin_rad, 0.25)
                + 0.15 * dist_seed
            )
            if cost < best_cost:
                best_cost = cost
                best_sol = sol
            # Fast exit if primary seed already converged cleanly with healthy >= 6 deg wrist margin
            if idx_s == 0 and sol.ok and sol.min_joint_margin_rad >= 0.10:
                break

        assert best_sol is not None
        return best_sol

    def _solve_10dof_from_seed(
        self,
        *,
        side: str,
        pt: np.ndarray,
        rt: Rotation,
        r_loc: np.ndarray,
        x0: np.ndarray,
        x_pref: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        up_ee: np.ndarray,
        free_z_yaw: bool,
        table_z: float | None,
        w_rot: float,
        w_yaw_free: float,
        torso_effort_scale: float,
        max_iters: int,
        pos_tol_m: float,
        rot_tol_deg: float,
    ) -> WholeBodySingleArmSolution:
        x = np.clip(x0.copy(), lo, hi)
        arm_lim = np.column_stack([lo[3:], hi[3:]])

        # Diagonal Levenberg-Marquardt damping weights: prefer agile arm DOFs first, smoothly recruit torso/lift
        tes = float(max(0.2, torso_effort_scale))
        d_reg = np.array(
            [0.20 * tes, 0.075 * tes, 0.095 * tes, 0.025, 0.030, 0.025, 0.025, 0.020, 0.035, 0.030],
            dtype=np.float64,
        )
        # Nullspace posture & wrist-centering weights (stronger on wrist_pitch idx 8 & wrist_yaw idx 9)
        w_null = np.array([0.03, 0.02, 0.03, 0.025, 0.035, 0.025, 0.025, 0.03, 0.14, 0.09], dtype=np.float64)

        iters_used = 0
        min_clr_target = float(hl.DEFAULT_TORSO_CLEARANCE_M) + 0.002  # 27 mm interior safety target (>= 25 mm)
        for it in range(1, int(max_iters) + 1):
            iters_used = it
            jac, pg, rg, _ = self.jacobian_10dof(side, x[3:], waist=x[1:3], lift=float(x[0]), reach=r_loc)
            e_pos = pt - pg
            rv_w = (rt * rg.inv()).as_rotvec()

            z_bottle_w = rg.apply(up_ee)
            tilt_deg = float(math.degrees(math.acos(float(np.clip(z_bottle_w[2], -1.0, 1.0)))))
            pos_err = float(np.linalg.norm(e_pos))
            rot_deg = float(math.degrees(np.linalg.norm(rv_w)))

            ang_check = tilt_deg if free_z_yaw else rot_deg
            clr_now = float(hl.arm_torso_clearance(x[3:], side))
            if pos_err <= pos_tol_m and ang_check <= rot_tol_deg and clr_now >= hl.DEFAULT_TORSO_CLEARANCE_M - 5e-4:
                if table_z is None or self._table_clearance_ok(side, x, table_z):
                    break

            rot_scale = np.array(
                [w_rot, w_rot, w_yaw_free if free_z_yaw else w_rot],
                dtype=np.float64,
            )
            err_rows = [e_pos, rot_scale * rv_w]
            j_rows = [jac[:3], rot_scale[:, None] * jac[3:]]

            # Coupled whole-body torso-clearance row: when arm approaches 27 mm of torso, add linearized
            # clearance residual so the 10-DoF solver automatically recruits waist_yaw/pitch/lift instead of stalling!
            if clr_now < min_clr_target + 0.006:
                g_clr = self._torso_clearance_grad(x[3:], side, clr_now)
                clr_err = max(0.0, min_clr_target - clr_now)
                w_clr = 8.0 if clr_now < min_clr_target else 2.5
                row_clr = np.zeros((1, 10), dtype=np.float64)
                row_clr[0, 3:] = w_clr * g_clr
                j_rows.append(row_clr)
                err_rows.append(np.array([w_clr * clr_err], dtype=np.float64))

            err_vec = np.concatenate(err_rows)
            j_weighted = np.vstack(j_rows)

            # Smooth interior barrier pushing wrist_pitch (idx 8) & wrist_yaw (idx 9) away from hard limits
            q_bias = w_null * (x_pref - x)
            for j_idx in (8, 9, 4):
                span = max(hi[j_idx] - lo[j_idx], 1e-3)
                d_lo = x[j_idx] - lo[j_idx]
                d_hi = hi[j_idx] - x[j_idx]
                thresh = 0.14 * span
                if d_lo < thresh:
                    q_bias[j_idx] += 0.16 * (thresh - d_lo) / thresh
                if d_hi < thresh:
                    q_bias[j_idx] -= 0.16 * (thresh - d_hi) / thresh

            # Tabletop elbow/wrist clearance lift bias if table_z supplied
            if table_z is not None:
                kpts = self.arm_keypoint_heights_w(side, x[3:], waist=x[1:3], lift=float(x[0]))
                el_pen = (float(table_z) + 0.045) - float(kpts["elbow"][2])
                if el_pen > 0.0:
                    q_bias[0] += 0.35 * el_pen  # raise lift column gently
                    q_bias[3] -= 0.40 * el_pen  # raise upper arm (negative shoulder_pitch lifts elbow!)

            # Active-set bounded damped Gauss-Newton step (2 active-set passes for stuck limits)
            free = np.ones(10, dtype=bool)
            for j_i in range(10):
                if hi[j_i] - lo[j_i] < 1e-7:
                    free[j_i] = False

            dq = np.zeros(10, dtype=np.float64)
            for _ in range(2):
                idx_f = np.flatnonzero(free)
                if len(idx_f) == 0:
                    break
                jf = j_weighted[:, idx_f]
                df = d_reg[idx_f]
                h_mat = jf.T @ jf + np.diag(df * df + 1e-4)
                # Nullspace projector on free variables
                pinv_f = np.linalg.solve(h_mat, jf.T)
                dq_task_f = pinv_f @ err_vec
                null_f = (np.eye(len(idx_f)) - pinv_f @ jf) @ q_bias[idx_f]
                dq_f = dq_task_f + null_f
                dq = np.zeros(10, dtype=np.float64)
                dq[idx_f] = dq_f
                stuck = ((x <= lo + 1e-6) & (dq < 0.0)) | ((x >= hi - 1e-6) & (dq > 0.0))
                if not np.any(stuck & free):
                    break
                free &= ~stuck

            # Trust-region step cap (lift <= 0.04 m/iter, angles <= 0.25 rad/iter)
            scale = 1.0
            if abs(dq[0]) > 0.040:
                scale = min(scale, 0.040 / abs(dq[0]))
            max_ang = float(np.max(np.abs(dq[1:]))) if len(dq) > 1 else 0.0
            if max_ang > 0.25:
                scale = min(scale, 0.25 / max_ang)
            x = np.clip(x + scale * dq, lo, hi)

        # Final hard safety projection guaranteeing >= 25 mm torso clearance
        if float(hl.arm_torso_clearance(x[3:], side)) < hl.DEFAULT_TORSO_CLEARANCE_M:
            x[3:] = hl.project_arm_clear_of_torso(x[3:], side, arm_lim, profile=self.human_profile)

        _, pg, rg, _ = self.jacobian_10dof(side, x[3:], waist=x[1:3], lift=float(x[0]), reach=r_loc)
        pos_err = float(np.linalg.norm(pt - pg))
        rv_w = (rt * rg.inv()).as_rotvec()
        rot_deg = float(math.degrees(np.linalg.norm(rv_w)))
        z_bottle_w = rg.apply(up_ee)
        tilt_deg = float(math.degrees(math.acos(float(np.clip(z_bottle_w[2], -1.0, 1.0)))))
        clr_m = float(hl.arm_torso_clearance(x[3:], side))
        margins = np.minimum(x[3:] - arm_lim[:, 0], arm_lim[:, 1] - x[3:])
        min_margin = float(np.min(margins))
        ang_ok = (tilt_deg <= max(rot_tol_deg, 1.5)) if free_z_yaw else (rot_deg <= max(rot_tol_deg, 2.0))
        ok = bool(pos_err <= max(pos_tol_m, 0.004) and ang_ok and clr_m >= hl.DEFAULT_TORSO_CLEARANCE_M - 2e-3)

        return WholeBodySingleArmSolution(
            ok=ok,
            side=side,
            q_arm=x[3:].copy(),
            waist=np.array([x[1], x[2]], dtype=np.float64),
            lift=float(x[0]),
            pos_err_m=pos_err,
            rot_err_deg=rot_deg,
            tilt_err_deg=tilt_deg,
            torso_clearance_m=clr_m,
            min_joint_margin_rad=min_margin,
            ee_pos_w=pg,
            ee_rot_w=rg,
            iterations=iters_used,
        )

    @staticmethod
    def _torso_clearance_grad(q7: np.ndarray, side: str, c0: float | None = None) -> np.ndarray:
        base_c = float(hl.arm_torso_clearance(q7, side)) if c0 is None else float(c0)
        eps = 1e-4
        grad = np.zeros(7, dtype=np.float64)
        for i in range(7):
            qp = q7.copy()
            qp[i] += eps
            grad[i] = (float(hl.arm_torso_clearance(qp, side)) - base_c) / eps
        return grad

    def _table_clearance_ok(self, side: str, x10: np.ndarray, table_z: float) -> bool:
        kpts = self.arm_keypoint_heights_w(side, x10[3:], waist=x10[1:3], lift=float(x10[0]))
        el_ok = float(kpts["elbow"][2]) >= float(table_z) + 0.038
        wr_ok = float(kpts["wrist"][2]) >= float(table_z) + 0.030
        return bool(el_ok and wr_ok)

    def step_single_arm(
        self,
        side: str,
        target_pos_w: Sequence[float] | np.ndarray,
        target_rot_w: Rotation | Sequence[float] | np.ndarray,
        *,
        q_arm_cur: Sequence[float] | np.ndarray,
        waist_cur: Sequence[float] | np.ndarray,
        lift_cur: float,
        reach: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        mode: str = "natural",
        free_z_yaw: bool = False,
        lock_waist_yaw: bool = False,
        lock_waist_pitch: bool = False,
        lock_lift: bool = False,
        table_z: float | None = None,
        gain_arm: float = 0.78,
        max_arm_step_rad: float = 0.08,
        max_waist_step_rad: float = 0.015,
        max_lift_step_m: float = 0.0025,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Velocity-bounded 30 Hz online whole-body tracking step returning ``(q_arm_cmd, waist_cmd, lift_cmd)``."""
        q_c = np.asarray(q_arm_cur, dtype=np.float64).reshape(7)
        w_c = np.asarray(waist_cur, dtype=np.float64).reshape(2)
        l_c = float(lift_cur)
        sol = self.solve_single_arm(
            side,
            target_pos_w,
            target_rot_w,
            reach=reach,
            seed_q_arm=q_c,
            seed_waist=w_c,
            seed_lift=l_c,
            mode=mode,
            free_z_yaw=free_z_yaw,
            lock_waist_yaw=lock_waist_yaw,
            lock_waist_pitch=lock_waist_pitch,
            lock_lift=lock_lift,
            table_z=table_z,
            max_iters=14,
            multi_start=False,
        )
        arm_lim = self.arm_limits[side]
        dq_arm = np.clip(float(gain_arm) * (sol.q_arm - q_c), -float(max_arm_step_rad), float(max_arm_step_rad))
        q_next = np.clip(q_c + dq_arm, arm_lim[:, 0], arm_lim[:, 1])
        q_next = hl.project_arm_clear_of_torso(q_next, side, arm_lim, profile=self.human_profile)

        dw = np.clip(sol.waist - w_c, -float(max_waist_step_rad), float(max_waist_step_rad))
        w_next = np.array(
            [
                float(np.clip(w_c[0] + dw[0], self.waist_yaw_bounds[0], self.waist_yaw_bounds[1])),
                float(np.clip(w_c[1] + dw[1], self.waist_pitch_bounds[0], self.waist_pitch_bounds[1])),
            ],
            dtype=np.float64,
        )
        dl = float(np.clip(sol.lift - l_c, -float(max_lift_step_m), float(max_lift_step_m)))
        l_next = float(np.clip(l_c + dl, self.lift_bounds[0], self.lift_bounds[1]))
        return q_next, w_next, l_next

    def jacobian_17dof(
        self,
        q_left: Sequence[float] | np.ndarray,
        q_right: Sequence[float] | np.ndarray,
        *,
        waist: Sequence[float] | np.ndarray = (0.0, 0.14),
        lift: float = 0.070,
        reach_left: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        reach_right: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    ) -> tuple[np.ndarray, np.ndarray, Rotation, np.ndarray, Rotation]:
        """Analytical (12, 17) dual-arm Jacobian wrt ``[lift, wy, wp, qL0..6, qR0..6]``."""
        j_l, p_l, r_l, _ = self.jacobian_10dof("left", q_left, waist=waist, lift=lift, reach=reach_left)
        j_r, p_r, r_r, _ = self.jacobian_10dof("right", q_right, waist=waist, lift=lift, reach=reach_right)
        jac17 = np.zeros((12, 17), dtype=np.float64)
        jac17[:6, :3] = j_l[:, :3]
        jac17[:6, 3:10] = j_l[:, 3:]
        jac17[6:, :3] = j_r[:, :3]
        jac17[6:, 10:17] = j_r[:, 3:]
        return jac17, p_l, r_l, p_r, r_r

    def solve_dual_arm(
        self,
        left_pos_w: Sequence[float] | np.ndarray,
        left_rot_w: Rotation | Sequence[float] | np.ndarray,
        right_pos_w: Sequence[float] | np.ndarray,
        right_rot_w: Rotation | Sequence[float] | np.ndarray,
        *,
        reach_left: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        reach_right: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        seed_q_left: Sequence[float] | np.ndarray | None = None,
        seed_q_right: Sequence[float] | np.ndarray | None = None,
        seed_waist: Sequence[float] | np.ndarray = (0.0, 0.14),
        seed_lift: float = 0.070,
        lock_waist_yaw: bool = False,
        lock_waist_pitch: bool = False,
        lock_lift: bool = False,
        w_rot: float = 0.45,
        torso_effort_scale: float = 1.8,
        max_iters: int = 90,
        pos_tol_m: float = 0.002,
        rot_tol_deg: float = 1.2,
    ) -> WholeBodyDualArmSolution:
        """Jointly solve 17-DoF ``(lift, wy, wp, q_left7, q_right7)`` with a single shared torso posture."""
        pt_l = np.asarray(left_pos_w, dtype=np.float64).reshape(3)
        rt_l = _as_rotation(left_rot_w)
        pt_r = np.asarray(right_pos_w, dtype=np.float64).reshape(3)
        rt_r = _as_rotation(right_rot_w)

        lo_l, hi_l = self.bounds_10dof(
            "left",
            lock_waist_yaw=lock_waist_yaw,
            lock_waist_pitch=lock_waist_pitch,
            lock_lift=lock_lift,
            seed_waist=seed_waist,
            seed_lift=seed_lift,
        )
        lo_r, hi_r = self.bounds_10dof("right")
        lo = np.r_[lo_l[:3], lo_l[3:], lo_r[3:]]
        hi = np.r_[hi_l[:3], hi_l[3:], hi_r[3:]]

        pref_l = self.default_posture_10dof("left", mode="natural")
        pref_r = self.default_posture_10dof("right", mode="natural")
        x_pref = np.clip(np.r_[pref_l[:3], pref_l[3:], pref_r[3:]], lo, hi)

        ql0 = pref_l[3:] if seed_q_left is None else np.asarray(seed_q_left, dtype=np.float64).reshape(7)
        qr0 = pref_r[3:] if seed_q_right is None else np.asarray(seed_q_right, dtype=np.float64).reshape(7)
        x = np.clip(np.r_[float(seed_lift), float(seed_waist[0]), float(seed_waist[1]), ql0, qr0], lo, hi)

        arm_lim_l = np.column_stack([lo[3:10], hi[3:10]])
        arm_lim_r = np.column_stack([lo[10:17], hi[10:17]])
        tes = float(max(0.2, torso_effort_scale))
        d_arm = np.array([0.025, 0.030, 0.025, 0.025, 0.020, 0.035, 0.030], dtype=np.float64)
        d_reg = np.r_[0.18 * tes, 0.070 * tes, 0.090 * tes, d_arm, d_arm]
        w_null_arm = np.array([0.025, 0.035, 0.025, 0.025, 0.03, 0.12, 0.08], dtype=np.float64)
        w_null = np.r_[0.03, 0.02, 0.03, w_null_arm, w_null_arm]

        iters_used = 0
        min_clr_target = float(hl.DEFAULT_TORSO_CLEARANCE_M) + 0.002
        for it in range(1, int(max_iters) + 1):
            iters_used = it
            jac17, pg_l, rg_l, pg_r, rg_r = self.jacobian_17dof(
                x[3:10],
                x[10:17],
                waist=x[1:3],
                lift=float(x[0]),
                reach_left=reach_left,
                reach_right=reach_right,
            )
            e_pl = pt_l - pg_l
            e_rl = (rt_l * rg_l.inv()).as_rotvec()
            e_pr = pt_r - pg_r
            e_rr = (rt_r * rg_r.inv()).as_rotvec()

            el_m = float(np.linalg.norm(e_pl))
            er_m = float(np.linalg.norm(e_pr))
            rl_d = float(math.degrees(np.linalg.norm(e_rl)))
            rr_d = float(math.degrees(np.linalg.norm(e_rr)))
            cl_l = float(hl.arm_torso_clearance(x[3:10], "left"))
            cl_r = float(hl.arm_torso_clearance(x[10:17], "right"))
            if (
                max(el_m, er_m) <= pos_tol_m
                and max(rl_d, rr_d) <= rot_tol_deg
                and min(cl_l, cl_r) >= hl.DEFAULT_TORSO_CLEARANCE_M - 5e-4
            ):
                break

            j_w = jac17.copy()
            j_w[3:6] *= w_rot
            j_w[9:12] *= w_rot
            j_rows = [j_w]
            err_rows = [np.r_[e_pl, w_rot * e_rl, e_pr, w_rot * e_rr]]

            if cl_l < min_clr_target + 0.006:
                gl = self._torso_clearance_grad(x[3:10], "left", cl_l)
                wc = 8.0 if cl_l < min_clr_target else 2.5
                row_l = np.zeros((1, 17), dtype=np.float64)
                row_l[0, 3:10] = wc * gl
                j_rows.append(row_l)
                err_rows.append(np.array([wc * max(0.0, min_clr_target - cl_l)], dtype=np.float64))
            if cl_r < min_clr_target + 0.006:
                gr = self._torso_clearance_grad(x[10:17], "right", cl_r)
                wc = 8.0 if cl_r < min_clr_target else 2.5
                row_r = np.zeros((1, 17), dtype=np.float64)
                row_r[0, 10:17] = wc * gr
                j_rows.append(row_r)
                err_rows.append(np.array([wc * max(0.0, min_clr_target - cl_r)], dtype=np.float64))

            j_full = np.vstack(j_rows)
            err_full = np.concatenate(err_rows)

            q_bias = w_null * (x_pref - x)
            free = (hi - lo) >= 1e-7
            dq = np.zeros(17, dtype=np.float64)
            for _ in range(2):
                idx_f = np.flatnonzero(free)
                if len(idx_f) == 0:
                    break
                jf = j_full[:, idx_f]
                df = d_reg[idx_f]
                h_mat = jf.T @ jf + np.diag(df * df + 1e-4)
                pinv_f = np.linalg.solve(h_mat, jf.T)
                dq_f = pinv_f @ err_full + (np.eye(len(idx_f)) - pinv_f @ jf) @ q_bias[idx_f]
                dq = np.zeros(17, dtype=np.float64)
                dq[idx_f] = dq_f
                stuck = ((x <= lo + 1e-6) & (dq < 0.0)) | ((x >= hi - 1e-6) & (dq > 0.0))
                if not np.any(stuck & free):
                    break
                free &= ~stuck

            scale = 1.0
            if abs(dq[0]) > 0.040:
                scale = min(scale, 0.040 / abs(dq[0]))
            max_ang = float(np.max(np.abs(dq[1:])))
            if max_ang > 0.25:
                scale = min(scale, 0.25 / max_ang)
            x = np.clip(x + scale * dq, lo, hi)

        if float(hl.arm_torso_clearance(x[3:10], "left")) < hl.DEFAULT_TORSO_CLEARANCE_M:
            x[3:10] = hl.project_arm_clear_of_torso(x[3:10], "left", arm_lim_l, profile=self.human_profile)
        if float(hl.arm_torso_clearance(x[10:17], "right")) < hl.DEFAULT_TORSO_CLEARANCE_M:
            x[10:17] = hl.project_arm_clear_of_torso(x[10:17], "right", arm_lim_r, profile=self.human_profile)

        _, pg_l, rg_l, pg_r, rg_r = self.jacobian_17dof(
            x[3:10], x[10:17], waist=x[1:3], lift=float(x[0]), reach_left=reach_left, reach_right=reach_right
        )
        el_m = float(np.linalg.norm(pt_l - pg_l))
        er_m = float(np.linalg.norm(pt_r - pg_r))
        rl_d = float(math.degrees(np.linalg.norm((rt_l * rg_l.inv()).as_rotvec())))
        rr_d = float(math.degrees(np.linalg.norm((rt_r * rg_r.inv()).as_rotvec())))
        min_clr = min(
            float(hl.arm_torso_clearance(x[3:10], "left")),
            float(hl.arm_torso_clearance(x[10:17], "right")),
        )
        ok = bool(
            max(el_m, er_m) <= max(pos_tol_m, 0.005)
            and max(rl_d, rr_d) <= max(rot_tol_deg, 2.5)
            and min_clr >= hl.DEFAULT_TORSO_CLEARANCE_M - 2e-3
        )
        return WholeBodyDualArmSolution(
            ok=ok,
            q_left=x[3:10].copy(),
            q_right=x[10:17].copy(),
            waist=np.array([x[1], x[2]], dtype=np.float64),
            lift=float(x[0]),
            left_pos_err_m=el_m,
            right_pos_err_m=er_m,
            left_rot_err_deg=rl_d,
            right_rot_err_deg=rr_d,
            min_torso_clearance_m=min_clr,
            iterations=iters_used,
        )


@dataclass
class ObjectCentricDualArmCoordinator:
    """Object-centric bimanual planner binding left & right hands to a single object SE(3) frame.

    Instead of planning independent world-frame trajectories ``T_left(t)`` and ``T_right(t)`` (which tear
    or crush a shared box/bottle/bag whenever one arm lags by 1-2 frames), both hands stay rigidly bound
    via ``T_obj_to_left`` and ``T_obj_to_right`` to ``T_obj(t)``:

        T_left_w(t)  = T_obj_ref_w(t) @ T_squeeze_left(s)  @ T_obj_to_left
        T_right_w(t) = T_obj_ref_w(t) @ T_twist_right(phi) @ T_squeeze_right(s) @ T_obj_to_right

    where ``T_obj_ref_w(t)`` optionally blends the planned object pose with the live measured object pose
    (``measured_tracking_gain``) so transient tracking lag never builds destructive internal forces.
    """

    T_obj_to_left: np.ndarray  # (4, 4) left hand frame in object frame
    T_obj_to_right: np.ndarray  # (4, 4) right hand frame in object frame
    closing_axis_obj: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0], dtype=np.float64))
    twist_axis_obj: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float64))
    twist_pivot_obj: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    max_lag_compensation_m: float = 0.035

    def __post_init__(self) -> None:
        self.T_obj_to_left = np.asarray(self.T_obj_to_left, dtype=np.float64).reshape(4, 4).copy()
        self.T_obj_to_right = np.asarray(self.T_obj_to_right, dtype=np.float64).reshape(4, 4).copy()
        ca = np.asarray(self.closing_axis_obj, dtype=np.float64).reshape(3)
        self.closing_axis_obj = ca / max(float(np.linalg.norm(ca)), 1e-12)
        ta = np.asarray(self.twist_axis_obj, dtype=np.float64).reshape(3)
        self.twist_axis_obj = ta / max(float(np.linalg.norm(ta)), 1e-12)
        self.twist_pivot_obj = np.asarray(self.twist_pivot_obj, dtype=np.float64).reshape(3).copy()

    @classmethod
    def from_captured_grasps(
        cls,
        obj_pos_w: Sequence[float] | np.ndarray,
        obj_rot_w: Rotation | Sequence[float] | np.ndarray,
        left_pos_w: Sequence[float] | np.ndarray,
        left_rot_w: Rotation | Sequence[float] | np.ndarray,
        right_pos_w: Sequence[float] | np.ndarray,
        right_rot_w: Rotation | Sequence[float] | np.ndarray,
        *,
        twist_axis_obj: Sequence[float] | np.ndarray = (0.0, 0.0, 1.0),
        twist_pivot_obj: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    ) -> ObjectCentricDualArmCoordinator:
        """Capture exact ``T_obj_to_left`` and ``T_obj_to_right`` at the moment both hands establish contact."""
        t_obj = pose_to_matrix(obj_pos_w, obj_rot_w)
        t_obj_inv = np.linalg.inv(t_obj)
        t_l_obj = t_obj_inv @ pose_to_matrix(left_pos_w, left_rot_w)
        t_r_obj = t_obj_inv @ pose_to_matrix(right_pos_w, right_rot_w)
        # Auto-orient closing axis from right -> left in object frame so +squeeze presses inward symmetrically
        span_obj = t_l_obj[:3, 3] - t_r_obj[:3, 3]
        nrm = float(np.linalg.norm(span_obj))
        closing = (span_obj / nrm) if nrm > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return cls(
            T_obj_to_left=t_l_obj,
            T_obj_to_right=t_r_obj,
            closing_axis_obj=closing,
            twist_axis_obj=np.asarray(twist_axis_obj, dtype=np.float64),
            twist_pivot_obj=np.asarray(twist_pivot_obj, dtype=np.float64),
        )

    def hand_targets_for_object_pose(
        self,
        planned_obj_pos_w: Sequence[float] | np.ndarray,
        planned_obj_rot_w: Rotation | Sequence[float] | np.ndarray,
        *,
        measured_obj_pos_w: Sequence[float] | np.ndarray | None = None,
        measured_obj_rot_w: Rotation | Sequence[float] | np.ndarray | None = None,
        measured_blend: float = 0.5,
        squeeze_m: float = 0.0,
        right_twist_rad: float = 0.0,
    ) -> tuple[np.ndarray, Rotation, np.ndarray, Rotation]:
        """Compute coupled ``(left_pos_w, left_rot_w, right_pos_w, right_rot_w)`` for target object pose."""
        p_plan = np.asarray(planned_obj_pos_w, dtype=np.float64).reshape(3)
        r_plan = _as_rotation(planned_obj_rot_w)

        if measured_obj_pos_w is not None and measured_obj_rot_w is not None and measured_blend > 0.0:
            alpha = float(np.clip(measured_blend, 0.0, 1.0))
            p_meas = np.asarray(measured_obj_pos_w, dtype=np.float64).reshape(3)
            dp = p_meas - p_plan
            dp_norm = float(np.linalg.norm(dp))
            if dp_norm > self.max_lag_compensation_m:
                dp = dp * (self.max_lag_compensation_m / dp_norm)
            p_ref = p_plan + alpha * dp
            r_meas = _as_rotation(measured_obj_rot_w)
            drv = (r_meas * r_plan.inv()).as_rotvec()
            r_ref = Rotation.from_rotvec(alpha * drv) * r_plan
        else:
            p_ref, r_ref = p_plan, r_plan

        t_obj_ref = pose_to_matrix(p_ref, r_ref)

        # Symmetric inward squeeze along closing_axis_obj (left is at +closing, right is at -closing)
        half_sq = 0.5 * float(squeeze_m)
        t_sq_l = np.eye(4, dtype=np.float64)
        t_sq_l[:3, 3] = -half_sq * self.closing_axis_obj
        t_sq_r = np.eye(4, dtype=np.float64)
        t_sq_r[:3, 3] = +half_sq * self.closing_axis_obj

        # Optional relative right-hand axial rotation around twist_pivot_obj (e.g., bottle cap twist / pour)
        t_twist_r = np.eye(4, dtype=np.float64)
        if abs(float(right_twist_rad)) > 1e-9:
            r_tw = Rotation.from_rotvec(self.twist_axis_obj * float(right_twist_rad)).as_matrix()
            t_twist_r[:3, :3] = r_tw
            t_twist_r[:3, 3] = self.twist_pivot_obj - r_tw @ self.twist_pivot_obj

        t_l_w = t_obj_ref @ t_sq_l @ self.T_obj_to_left
        t_r_w = t_obj_ref @ t_twist_r @ t_sq_r @ self.T_obj_to_right
        p_l, r_l = matrix_to_pose(t_l_w)
        p_r, r_r = matrix_to_pose(t_r_w)
        return p_l, r_l, p_r, r_r

    def solve_coupled(
        self,
        solver: WholeBodyIKSolver,
        planned_obj_pos_w: Sequence[float] | np.ndarray,
        planned_obj_rot_w: Rotation | Sequence[float] | np.ndarray,
        *,
        reach_left: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        reach_right: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        measured_obj_pos_w: Sequence[float] | np.ndarray | None = None,
        measured_obj_rot_w: Rotation | Sequence[float] | np.ndarray | None = None,
        measured_blend: float = 0.5,
        squeeze_m: float = 0.0,
        right_twist_rad: float = 0.0,
        seed_q_left: Sequence[float] | np.ndarray | None = None,
        seed_q_right: Sequence[float] | np.ndarray | None = None,
        seed_waist: Sequence[float] | np.ndarray = (0.0, 0.14),
        seed_lift: float = 0.070,
        **ik_kwargs: Any,
    ) -> WholeBodyDualArmSolution:
        """One-call Object-Centric -> 17-DoF Shared-Torso Dual-Arm IK solve."""
        p_l, r_l, p_r, r_r = self.hand_targets_for_object_pose(
            planned_obj_pos_w,
            planned_obj_rot_w,
            measured_obj_pos_w=measured_obj_pos_w,
            measured_obj_rot_w=measured_obj_rot_w,
            measured_blend=measured_blend,
            squeeze_m=squeeze_m,
            right_twist_rad=right_twist_rad,
        )
        return solver.solve_dual_arm(
            p_l,
            r_l,
            p_r,
            r_r,
            reach_left=reach_left,
            reach_right=reach_right,
            seed_q_left=seed_q_left,
            seed_q_right=seed_q_right,
            seed_waist=seed_waist,
            seed_lift=seed_lift,
            **ik_kwargs,
        )


__all__ = [
    "ARM_JOINT_ORDER",
    "DEFAULT_LIFT_BOUNDS",
    "DEFAULT_ROOT_POS",
    "DEFAULT_ROOT_ROT",
    "DEFAULT_URDF",
    "DEFAULT_WAIST_PITCH_BOUNDS",
    "DEFAULT_WAIST_YAW_BOUNDS",
    "ObjectCentricDualArmCoordinator",
    "WholeBodyDualArmSolution",
    "WholeBodyIKSolver",
    "WholeBodySingleArmSolution",
    "matrix_to_pose",
    "pose_to_matrix",
]
