import numpy as np

from env.robot_manager.robot_class.g1d_sysid import (
    G1D_BODY_IDEAL,
    G1D_BODY_SYSID,
    AxisResponseSim,
    body_sysid_profile,
    resolve_body_sysid,
)
from env.robot_manager.robot_class.x5 import X5

# Official G1-D interface (unitree_sdk2 example/g1/g1d, AgvClient): the waist is low-level motors 12 WaistYaw and
# 14 WaistPitch, position-controlled; the lift column is one height in m (rt/hispeed_state); the Flagship chassis
# takes Move(vx, vyaw). The URDF names the waist joints by the wrong axes: torso_Joint turns about z, Yaw_Joint about y.
WAIST_JOINTS = ["torso_Joint", "Yaw_Joint"]  # waist_joint_state: [yaw, pitch] rad
LIFT_JOINTS = ["LZ_mt_Joint", "LZ_it_Joint"]  # lift_joint_state: [height] m, 0..0.42, split equally over the stages
WAIST_LIMITS = np.array([[-2.7053, 2.7053], [-0.04363, 2.3562]])  # URDF [yaw, pitch] rad
LIFT_LIMITS = np.array([0.0, 0.42])  # combined two-stage lift stroke (m)
BASE_JOINTS = ["base_x_joint", "base_y_joint", "base_yaw_joint"]  # g1d_mobile_dex1.urdf, in the start-pose frame
BASE_LIMITS = np.array(G1D_BODY_SYSID.base_limits, dtype=float)  # [vx m/s, vyaw rad/s], AgvClient.Move limits
# A blocked chassis stalls instead of winding up force: its target leads the measured pose by at most this (m, rad).
BASE_LEAD = np.array(G1D_BODY_SYSID.base_lead, dtype=float)
BASE_LEAD_IDEAL = np.array(G1D_BODY_IDEAL.base_lead, dtype=float)
# The Dex1-1 fingers share one motor and close symmetrically, centring what they grip; the URDF mimic tag is lost on
# import. While closing, neither finger's target leads the lagging finger by more than this (m; 1e4 N/m x 2 mm is the
# 20 N limit), so the free finger waits and the blocked one pushes the object to the centre.
FINGER_COUPLING = 0.002


def _resolve_g1d_calibration(cfg: dict) -> str | None:
    calib = cfg.get("calibration")
    return str(calib).strip().lower() if calib else None


# G1-D is one articulation with two arms (coupled); each arm reads Assets/Robots/<asset_name>/<config_key>_robot_config.yml.
class G1DLeft(X5):
    config_key = "left"
    asset_name = "g1d"
    finger_coupling = FINGER_COUPLING
    mobile_base = True

    def __init__(self, cfg: dict):
        self.calibration = _resolve_g1d_calibration(cfg)
        if self.calibration == "calibrated" and type(self).asset_name == "g1d":
            self.asset_name = "g1d_calib"
        super().__init__(cfg)
        # The body (waist, lift, chassis) is one per articulation and rides on the left arm's entry.
        if cfg.get("mobile") is not None:
            self.mobile = bool(cfg["mobile"])
        elif self.calibration == "calibrated":
            self.mobile = False
        else:
            self.mobile = bool(self.mobile_base or self.robot_name == "g1d_mobile")
        self.stationary_base = bool(cfg.get("stationary_base", False))
        self.body_sysid = resolve_body_sysid(cfg)
        self._base_response: dict[int, tuple[AxisResponseSim, AxisResponseSim]] = {}
        self.body_joints_name = WAIST_JOINTS + LIFT_JOINTS + (BASE_JOINTS if self.mobile else [])
        self.body_dims = {"waist_joint_state": 2, "lift_joint_state": 1}
        if self.mobile:
            self.body_dims["base_velocity"] = 2

    def _sysid_enabled(self) -> bool:
        val = getattr(self, "body_sysid", None)
        return resolve_body_sysid() if val is None else bool(val)

    def _get_base_response(self, env_idx: int, dt: float) -> tuple[AxisResponseSim, AxisResponseSim]:
        responses = getattr(self, "_base_response", None)
        if responses is None:
            responses = {}
            self._base_response = responses
        pair = responses.get(env_idx)
        if pair is None:
            prof = body_sysid_profile(self._sysid_enabled())
            pair = (AxisResponseSim(prof.linear, dt=dt), AxisResponseSim(prof.angular, dt=dt))
            responses[env_idx] = pair
        return pair

    def reset_body_state(self, env_ids=None) -> None:
        """Reset stateful chassis response filters (dead-time queues and slew states) between episodes."""
        responses = getattr(self, "_base_response", None)
        if not responses:
            return
        if env_ids is None:
            for lin, ang in responses.values():
                lin.reset()
                ang.reset()
            return
        for env_idx in env_ids:
            pair = responses.get(int(env_idx))
            if pair is not None:
                pair[0].reset()
                pair[1].reset()

    def body_state(self, q, qd):
        """Body joint positions and velocities (body_joints_name order) -> the body_dims keys, plus base_pose
        ([x, y, yaw] from the start pose) on the mobile version; base_velocity is in the chassis frame."""
        state = {"waist_joint_state": list(q[:2]), "lift_joint_state": [q[2] + q[3]]}
        if self.mobile:
            yaw = q[6]
            state["base_velocity"] = [qd[4] * np.cos(yaw) + qd[5] * np.sin(yaw), qd[6]]
            state["base_pose"] = list(q[4:7])
        return state

    def body_targets(self, command, target, q, dt, env_idx: int = 0):
        """Joint position and velocity targets for one control step from the body_dims command; `target` holds the
        last position targets and `q` the measured positions."""
        sysid_on = self._sysid_enabled()
        prof = body_sysid_profile(sysid_on)
        waist = np.clip(np.asarray(command["waist_joint_state"], dtype=float), WAIST_LIMITS[:, 0], WAIST_LIMITS[:, 1])
        desired_lift = float(np.clip(command["lift_joint_state"][0], LIFT_LIMITS[0], LIFT_LIMITS[1]))
        if sysid_on:
            cur_lift = float(target[2] + target[3])
            max_dh = prof.lift_max_speed * float(dt)
            next_lift = cur_lift + float(np.clip(desired_lift - cur_lift, -max_dh, max_dh))
            if abs(desired_lift - cur_lift) > 1e-9 and prof.lift_lead is not None:
                actual_lift = float(q[2] + q[3])
                next_lift = float(np.clip(next_lift, actual_lift - prof.lift_lead, actual_lift + prof.lift_lead))
            next_lift = float(np.clip(next_lift, LIFT_LIMITS[0], LIFT_LIMITS[1]))
            lift_stage_vel = (next_lift - cur_lift) / (2.0 * float(dt)) if dt > 0 else 0.0
        else:
            next_lift = desired_lift
            lift_stage_vel = 0.0
        lift = np.full(2, next_lift / 2.0)
        pos = np.concatenate([waist, lift])
        body_vel = np.array([0.0, 0.0, lift_stage_vel, lift_stage_vel])
        if not self.mobile:
            return pos, body_vel
        if getattr(self, "stationary_base", False):
            self.reset_body_state([env_idx])
            return np.concatenate([pos, np.zeros(3)]), np.concatenate([body_vel, np.zeros(3)])
        vx_cmd, vyaw_cmd = np.clip(command.get("base_velocity", (0.0, 0.0)), -BASE_LIMITS, BASE_LIMITS)
        if sysid_on:
            lin_sim, ang_sim = self._get_base_response(env_idx, dt)
            vx = lin_sim.step(float(vx_cmd), dt)
            vyaw = ang_sim.step(float(vyaw_cmd), dt)
            yaw_ref = target[6] + 0.5 * vyaw * dt
        else:
            vx, vyaw = float(vx_cmd), float(vyaw_cmd)
            yaw_ref = target[6]
        lead = np.asarray(prof.base_lead, dtype=float)
        vel = np.array([vx * np.cos(yaw_ref), vx * np.sin(yaw_ref), vyaw])
        base = np.clip(target[4:] + vel * dt, q[4:] - lead, q[4:] + lead)
        return np.concatenate([pos, base]), np.concatenate([body_vel, vel])


class G1DRight(X5):
    config_key = "right"
    asset_name = "g1d"
    finger_coupling = FINGER_COUPLING

    def __init__(self, cfg: dict):
        self.calibration = _resolve_g1d_calibration(cfg)
        if self.calibration == "calibrated" and type(self).asset_name == "g1d":
            self.asset_name = "g1d_calib"
        super().__init__(cfg)
