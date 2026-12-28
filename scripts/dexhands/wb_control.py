"""Shared whole-body stabilization, vessel leveling, and damped IK helpers for Sharpa dexhand experts."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.g1d import scripted_demo as sd


def level_rotation(obj_rot: Rotation) -> Rotation:
    """Minimal world rotation that brings a tilted object's ``+z`` axis back to world ``[0, 0, 1]`` upright."""
    up = obj_rot.apply(np.array([0.0, 0.0, 1.0]))
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(up, z)
    sin_a = float(np.linalg.norm(axis))
    if sin_a < 1e-6:
        return Rotation.identity()
    angle = float(np.arctan2(sin_a, float(np.dot(up, z))))
    return Rotation.from_rotvec((axis / sin_a) * angle)


def read_base_world_pose(
    env,
    body_rb,
    art,
    origin: np.ndarray,
    *,
    ref_root_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, float]:
    """Read live robot base ``(world_xy, base_yaw_rad)`` from ``AGV_link`` + ``body_state['base_pose']``."""
    bst = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0] if body_rb is not None else {}
    bp = bst.get("base_pose", (0.0, 0.0, 0.0))
    bx, by, byaw = float(bp[0]), float(bp[1]), float(bp[2])
    names = list(getattr(art, "body_names", ()) or ())
    if "AGV_link" in names and hasattr(getattr(art, "data", None), "body_link_pose_w"):
        from env.environment.isaaclab_compat import pose_wxyz

        agv_pose = sd.as_np(pose_wxyz(art.data.body_link_pose_w[0, names.index("AGV_link")]))
        agv_xy = agv_pose[:2] - np.asarray(origin, dtype=float)[:2]
        return np.array([float(agv_xy[0]), float(agv_xy[1])], dtype=np.float64), byaw
    root_pos = getattr(body_rb, "default_root_pos", None)
    r0x = float(root_pos[0]) if root_pos is not None and len(root_pos) >= 2 else float(ref_root_xy[0])
    r0y = float(root_pos[1]) if root_pos is not None and len(root_pos) >= 2 else float(ref_root_xy[1])
    return np.array([r0x - by, r0y + bx], dtype=np.float64), byaw


class ContinuousVesselLeveler:
    """Smooth bounded world-frame horizontal-axis orientation leveler (zero yaw drift, minimal steady-state sag)."""

    def __init__(
        self,
        hand_rot_ref: Rotation,
        *,
        max_trim_deg: float = 16.0,
        alpha: float = 0.26,
        leak: float = 0.995,
    ) -> None:
        self.hand_rot_ref = hand_rot_ref
        self.max_trim_rad = float(np.deg2rad(max_trim_deg))
        self.alpha = float(alpha)
        self.leak = float(leak)
        self.rv_trim = np.zeros(3, dtype=float)

    def target_rotation(self, vessel_rot_now: Rotation) -> Rotation:
        rv_err = level_rotation(vessel_rot_now).as_rotvec()
        rv_err[2] = 0.0
        desired = self.leak * self.rv_trim + self.alpha * rv_err
        norm = float(np.linalg.norm(desired))
        if norm > self.max_trim_rad:
            desired = desired * (self.max_trim_rad / norm)
        self.rv_trim = desired
        return Rotation.from_rotvec(self.rv_trim) * self.hand_rot_ref


class TorsoStabilizer:
    """Compensate transient compliant-waist deflection (``torso_Joint`` yaw + ``Yaw_Joint`` pitch) out of world IK.

    Under G1-D SysID (``waist_yaw kp=80, kd=3``; ``waist_pitch kp=500, kd=12``), naive world-frame dual-arm IK swings
    both heavy arms opposite to transient waist deflection, creating a ~1.6 Hz self-excited sway. Rotating the world
    IK target by ``(q_meas - q_cmd)`` breaks that positive feedback loop while preserving zero steady-state world
    error once the waist settles.
    """

    def __init__(self, env, body_rb, arm_key_obj, *, default_compensate_pitch: bool = True) -> None:
        self.env = env
        self.body_rb = body_rb
        self.art = arm_key_obj
        self.default_compensate_pitch = bool(default_compensate_pitch)
        self.origin = sd.as_np(env.scene_manager.env_origins[0])
        names = list(getattr(self.art, "body_names", []) or [])
        self.torso_idx = names.index("torso_link") if "torso_link" in names else None
        self.yaw_link_idx = names.index("Yaw_Link") if "Yaw_Link" in names else None

    def _link_pose(self, idx: int) -> tuple[np.ndarray, Rotation]:
        from env.environment.isaaclab_compat import pose_wxyz

        link = sd.as_np(pose_wxyz(self.art.data.body_link_pose_w[0, idx]))
        return link[:3] - self.origin, sd.from_wxyz(link[3:])

    def compensate_target(
        self,
        point: np.ndarray,
        rot_t: Rotation,
        waist_cmd: np.ndarray,
        *,
        compensate_pitch: bool | None = None,
    ) -> tuple[np.ndarray, Rotation]:
        if self.body_rb is None or not hasattr(getattr(self.art, "data", None), "body_link_pose_w"):
            return point, rot_t
        comp_pitch = self.default_compensate_pitch if compensate_pitch is None else bool(compensate_pitch)
        body = self.env.robot_manager.get_body_state(self.body_rb, env_idx_list=[0])[0]
        waist_meas = np.asarray(body["waist_joint_state"], dtype=float)
        d_yaw = float(np.clip(waist_meas[0] - float(waist_cmd[0]), -0.25, 0.25))
        d_pitch = float(np.clip(waist_meas[1] - float(waist_cmd[1]), -0.15, 0.15))

        p = np.asarray(point, dtype=float).copy()
        r = rot_t
        # Kinematic order: Yaw_Joint (pitch about local +Y) -> torso_Joint (yaw about local +Z)
        if comp_pitch and self.yaw_link_idx is not None and abs(d_pitch) > 1e-4:
            yl_pos, yl_rot = self._link_pose(self.yaw_link_idx)
            rp = Rotation.from_rotvec(d_pitch * yl_rot.apply(np.array([0.0, 1.0, 0.0])))
            p = yl_pos + rp.apply(p - yl_pos)
            r = rp * r
        if self.torso_idx is not None and abs(d_yaw) > 1e-4:
            tl_pos, tl_rot = self._link_pose(self.torso_idx)
            ry = Rotation.from_rotvec(d_yaw * tl_rot.apply(np.array([0.0, 0.0, 1.0])))
            p = tl_pos + ry.apply(p - tl_pos)
            r = ry * r
        return p, r


def damped_ik(
    arm,
    point: np.ndarray,
    rot_t: Rotation,
    *,
    stabilizer: TorsoStabilizer | None = None,
    waist_cmd: np.ndarray | None = None,
    gain: float = 0.5,
    compensate_pitch: bool = True,
    q_pref: np.ndarray | None = None,
    null_gain: float = 0.0,
    rot_weight: float = 0.3,
    null_mask: np.ndarray | None = None,
    require_physx_view: bool = False,
) -> np.ndarray:
    """Torso-stabilized, critically damped IK step with optional nullspace posture guidance."""
    if stabilizer is not None and waist_cmd is not None:
        point, rot_t = stabilizer.compensate_target(point, rot_t, waist_cmd, compensate_pitch=compensate_pitch)
    q_meas = arm.q()
    rw = float(rot_weight)
    use_dls = (q_pref is not None and null_gain > 0.0) or rw != 0.3
    if require_physx_view and not hasattr(getattr(arm, "key", None), "root_physx_view"):
        use_dls = False
    if use_dls:
        pos, rot = arm.pose()
        r = rot.apply(arm.REACH)
        err = np.r_[point - (pos + r), rw * (rot_t * rot.inv()).as_rotvec()]
        jac = sd.as_np(sd.link_jacobians(arm.key)[0, arm.body - 1][:, arm.cols]).reshape(6, -1)
        jac = np.r_[jac[:3] - np.cross(r, jac[3:].T).T, rw * jac[3:]]
        from scripts.dexhands import human_limits as _hl

        raw_lim = sd.as_np(arm.key.data.soft_joint_pos_limits[0, arm.cols]).reshape(-1, 2)
        lim = _hl.intersect_arm_limits(
            raw_lim,
            joint_names=_hl.arm_joint_names_from_arm(arm),
            arm_key=getattr(arm, "arm_key", None),
            margin=0.025,
        )
        dq = sd.plus_dls(jac, err, q_meas, lim)
        dq_null = np.zeros_like(q_meas)
        if q_pref is not None and null_gain > 0.0:
            pinv = jac.T @ np.linalg.inv(jac @ jac.T + 0.03**2 * np.eye(6))
            pref_err = float(null_gain) * (np.asarray(q_pref, dtype=float) - q_meas)
            if null_mask is not None:
                pref_err = pref_err * np.asarray(null_mask, dtype=float)
            dq_null = (np.eye(len(q_meas)) - pinv @ jac) @ pref_err
            if null_mask is not None:
                dq_null = dq_null * np.asarray(null_mask, dtype=float)
        q_ik = np.clip(q_meas + dq + dq_null, lim[:, 0], lim[:, 1])
        side = _hl.infer_arm_side(joint_names=_hl.arm_joint_names_from_arm(arm), arm_key=getattr(arm, "arm_key", None))
        if side is not None and len(q_ik) == 7:
            q_ik = np.clip(q_ik + _hl.torso_repulsion_dq(q_ik, side), lim[:, 0], lim[:, 1])
            q_ik = _hl.project_arm_clear_of_torso(q_ik, side, lim)
    else:
        q_ik = arm.ik(point, rot_t, smooth=True)
    return q_meas + float(gain) * (q_ik - q_meas)


__all__ = [
    "ContinuousVesselLeveler",
    "TorsoStabilizer",
    "damped_ik",
    "level_rotation",
    "read_base_world_pose",
]
