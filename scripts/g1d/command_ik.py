"""Command-state IK for scripted G1-D experts: solve each arm from its last commanded joints, not the measured ones.

The experts (scripts/g1d/scripted_demo.Arm and everything built on it: pour_beans_sharpa, x_anything_sharpa, and mobile
store demos) take one damped least-squares IK step a control step from the arm's *measured* joints and link pose.
The measured joints carry the PD tracking error, contact pushes and the solver's noise, so every step's command
re-jumps by them: the arms twitch even on straight waypoints, and a filter on the commands then slows the loop down.
With command-state IK the arm's state is the last joint command the expert sent; the link pose and Jacobian come
from the URDF chain (forward kinematics from the arm's base link, whose measured pose carries the waist, column and
chassis), so the commands form a clean trajectory a jerk filter can smooth. Where the arm cannot follow (pressed
against something), the command is drawn back toward the measured joints once their hands are more than
CORRECT_TOL or CORRECT_DEG apart, CORRECT_GAIN of the way a step, so a blocked hand does not wind up.

Off by default: only an entry point that calls `enable` changes anything, for every sd.Arm in that process.

    from scripts.g1d import command_ik
    command_ik.enable(env)                       # or OFW_COMMAND_IK=1 with command_ik.enable_from_env(env)
    for action in command_ik.watch(expert_actions(env)):   # records each arm command as the next IK state
        env.take_action(action)                  # (put smooth.stream(...) around watch(...), not inside)
"""

import os
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.g1d import scripted_demo as sd

ENV_VAR = "OFW_COMMAND_IK"
# m between the commanded and the measured grasp point before the command is drawn back
CORRECT_TOL = float(os.environ.get(f"{ENV_VAR}_TOL", "0.03"))
# deg between the commanded and the measured hand: a blocked wrist wound 17 deg up without moving the grasp point
# 3 cm and twisted a held tumbler over (16945)
CORRECT_DEG = float(os.environ.get(f"{ENV_VAR}_DEG", "5"))
CORRECT_GAIN = 0.15  # share of the joint gap closed a step while over it


def _vec(text, default=(0.0, 0.0, 0.0)):
    return np.array([float(v) for v in text.split()]) if text else np.array(default, float)


def _rot(axis, angle):
    return Rotation.from_rotvec(np.asarray(axis, float) / np.linalg.norm(axis) * angle).as_matrix()


def _origin(el):
    t = np.eye(4)
    if el is not None:
        t[:3, :3] = Rotation.from_euler("xyz", _vec(el.get("rpy"))).as_matrix()
        t[:3, 3] = _vec(el.get("xyz"))
    return t


class Chain:
    """URDF joints from `base` (the parent link of the arm's first joint) to the end effector link; movable ones in
    the order of `joint_names` (the arm's columns)."""

    def __init__(self, urdf, ee_link, joint_names):
        root = ET.parse(urdf).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain, link, need = [], ee_link, set(joint_names)
        while need:
            if link not in by_child:
                raise ValueError(f"{sorted(need)} not between {ee_link} and the root of {urdf}")
            joint = by_child[link]
            chain.append(joint)
            need.discard(joint.get("name"))
            link = joint.find("parent").get("link")
        self.base = link
        self.steps = []  # (origin 4x4, axis or None, column index)
        for joint in reversed(chain):
            moving = joint.get("type") in ("revolute", "continuous")
            col = joint_names.index(joint.get("name")) if moving else None
            if joint.get("type") not in ("fixed", "revolute", "continuous"):
                raise ValueError(f"unsupported joint {joint.get('name')} ({joint.get('type')}) in the arm chain")
            axis = _vec(joint.find("axis").get("xyz"), (1, 0, 0)) if moving else None
            self.steps.append((_origin(joint.find("origin")), axis, col))
        if sorted(c for *_, c in self.steps if c is not None) != list(range(len(joint_names))):
            raise ValueError(f"chain {self.base} -> {ee_link} does not hold exactly {joint_names}")

    def fk(self, q):
        """(base->ee 4x4, [(joint position, joint axis) in the base frame per column])."""
        t = np.eye(4)
        frames = [None] * len(q)
        for origin, axis, col in self.steps:
            t = t @ origin
            if axis is not None:
                frames[col] = (t[:3, 3].copy(), t[:3, :3] @ axis)
                m = np.eye(4)
                m[:3, :3] = _rot(axis, q[col])
                t = t @ m
        return t, frames

    def jacobian(self, q):
        """(base->ee 4x4, 6 x n geometric Jacobian of the ee link origin, base frame)."""
        t, frames = self.fk(q)
        p = t[:3, 3]
        jac = np.zeros((6, len(q)))
        for i, (pi, zi) in enumerate(frames):
            jac[:3, i] = np.cross(zi, p - pi)
            jac[3:, i] = zi
        return t, jac


class CommandState:
    """Per arm (action key): the chain, the base link's index and the last command."""

    def __init__(self, env):
        self.env = env
        self.chains, self.base_idx, self.cmd, self.over = {}, {}, {}, {}
        self.measured = set()  # arm keys solved from their measured joints for now (`suspend`)

    def setup(self, arm):
        key = arm.arm_key
        if key not in self.chains:
            names = [arm.key.joint_names[c] for c in arm.cols]
            chain = Chain(arm.key.cfg.spawn.asset_path, arm.robot.ee_link_name, names)
            self.chains[key], self.base_idx[key] = chain, arm.key.body_names.index(chain.base)
            self.cmd[key] = _measured_q(arm)
        return self.chains[key]

    def base_pose(self, arm):
        link = sd.as_np(sd.pose_wxyz(arm.key.data.body_link_pose_w[0, self.base_idx[arm.arm_key]]))
        return link[:3] - arm.origin, sd.from_wxyz(link[3:])

    def observe(self, action):
        for key, q in action.items():
            if key in self.cmd:
                self.cmd[key] = np.asarray(q, float).copy()


STATE = None
_MEASURED = {}


def _measured_q(arm):
    return sd.as_np(arm.key.data.joint_pos[0, arm.cols])


def _q(self):
    if self.arm_key in STATE.measured:
        return _MEASURED["q"](self)
    STATE.setup(self)
    return STATE.cmd[self.arm_key].copy()


def _pose(self):
    if self.arm_key in STATE.measured:
        return _MEASURED["pose"](self)
    chain = STATE.setup(self)
    base_p, base_r = STATE.base_pose(self)
    t, _ = chain.fk(STATE.cmd[self.arm_key])
    return base_p + base_r.apply(t[:3, 3]), base_r * Rotation.from_matrix(t[:3, :3])


def _ik(self, point, rot_t, smooth=False):
    """scripted_demo.Arm.ik on the commanded joints and the chain's Jacobian (same steps, same limits)."""
    if self.arm_key in STATE.measured:
        return _MEASURED["ik"](self, point, rot_t, smooth=smooth)
    chain = STATE.setup(self)
    _correct(self)
    q = STATE.cmd[self.arm_key].copy()
    base_p, base_r = STATE.base_pose(self)
    t, jac_b = chain.jacobian(q)
    rot = base_r * Rotation.from_matrix(t[:3, :3])
    pos = base_p + base_r.apply(t[:3, 3])
    r = rot.apply(self.REACH)
    err = np.r_[point - (pos + r), 0.3 * (rot_t * rot.inv()).as_rotvec()]
    if self.rest is not None:
        for part, most in zip((err[:3], err[3:]), (self.STEP_MAX[0], 0.3 * self.STEP_MAX[1])):
            part *= min(1.0, most / max(np.linalg.norm(part), 1e-9))
    rb = base_r.as_matrix()
    jac = np.r_[rb @ jac_b[:3], rb @ jac_b[3:]]
    jac = np.r_[jac[:3] - np.cross(r, jac[3:].T).T, 0.3 * jac[3:]]
    from scripts.dexhands import human_limits as _hl

    raw_lim = sd.as_np(self.key.data.soft_joint_pos_limits[0, self.cols]).reshape(-1, 2)
    lim = _hl.intersect_arm_limits(
        raw_lim,
        joint_names=_hl.arm_joint_names_from_arm(self),
        arm_key=self.arm_key,
        margin=0.025,
    )
    jnames = _hl.arm_joint_names_from_arm(self)
    side = _hl.infer_arm_side(joint_names=jnames, arm_key=self.arm_key)
    if smooth:
        q_out = np.clip(q + sd.plus_dls(jac, err, q, lim), lim[:, 0], lim[:, 1])
    else:
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.02**2 * np.eye(6), err)
        jac[:, (q + dq <= lim[:, 0]) & (dq < 0) | (q + dq >= lim[:, 1]) & (dq > 0)] = 0.0
        pinv = jac.T @ np.linalg.inv(jac @ jac.T + 0.02**2 * np.eye(6))
        step = pinv @ err
        if self.rest is not None:
            step += (np.eye(len(q)) - pinv @ jac) @ (self.REST_GAIN * (self.rest - q))
        q_out = np.clip(q + step, lim[:, 0], lim[:, 1])
    if side is not None and len(q_out) == 7:
        q_out = np.clip(q_out + _hl.torso_repulsion_dq(q_out, side), lim[:, 0], lim[:, 1])
        q_out = _hl.project_arm_clear_of_torso(q_out, side, lim)
    return q_out


def _correct(arm):
    """Draw the command back toward the measured joints while the arm is held more than CORRECT_TOL or CORRECT_DEG
    off it."""
    pos, rot = _pose(arm)
    m_pos, m_rot = measured_pose(arm)
    meas = m_pos + m_rot.apply(arm.REACH)
    gap = float(np.linalg.norm(pos + rot.apply(arm.REACH) - meas))
    turn = float(np.degrees((rot * m_rot.inv()).magnitude()))
    key = arm.arm_key
    over = gap > CORRECT_TOL or turn > CORRECT_DEG
    if over:
        q = STATE.cmd[key]
        STATE.cmd[key] = q + CORRECT_GAIN * (_measured_q(arm) - q)
        if not STATE.over.get(key):
            print(
                f"[command_ik] {key}: commanded hand {gap:.3f} m, {turn:.0f} deg off the measured one, drawing it back",
                flush=True,
            )
    STATE.over[key] = over


def enable(env):
    """Switch every sd.Arm in this process to command-state IK (q / pose / grasp_point / ik)."""
    global STATE
    STATE = CommandState(env)
    if not _MEASURED:
        _MEASURED.update(q=sd.Arm.q, pose=sd.Arm.pose, ik=sd.Arm.ik)
    sd.Arm.q, sd.Arm.pose, sd.Arm.ik = _q, _pose, _ik
    print("[command_ik] arms solved from their commanded joints", flush=True)
    return STATE


def disable():
    global STATE
    if _MEASURED:
        sd.Arm.q, sd.Arm.pose, sd.Arm.ik = _MEASURED["q"], _MEASURED["pose"], _MEASURED["ik"]
    STATE = None


def suspend(arm):
    """Solve `arm` from its measured joints until `resume` (a no-op when off). Its commands keep being recorded, so
    resuming picks up from the last one sent."""
    if STATE is not None:
        STATE.measured.add(arm.arm_key)


def resume(arm):
    if STATE is not None:
        STATE.measured.discard(arm.arm_key)


def measured_keys():
    """The live set of suspended arm keys (empty and unused when off): smooth.SmoothFilter's `passthrough`."""
    return STATE.measured if STATE is not None else set()


def measured_q(arm):
    """The arm's measured joints, whether or not command-state IK is on."""
    return _measured_q(arm)


def measured_pose(arm):
    """The ee link's measured (position, rotation), whether or not command-state IK is on."""
    link = sd.as_np(sd.pose_wxyz(arm.key.data.body_link_pose_w[0, arm.body]))
    return link[:3] - arm.origin, sd.from_wxyz(link[3:])


def enabled():
    return STATE is not None


def enable_from_env(env, default="0"):
    """enable(env) when $OFW_COMMAND_IK (else `default`) is 1; True if on."""
    if os.environ.get(ENV_VAR, default) == "1":
        enable(env)
        return True
    disable()
    return False


def watch(actions):
    """The expert's actions unchanged, each arm command recorded as that arm's next IK state (a no-op when off). The
    generator's return value is passed on."""
    actions = iter(actions)
    while True:
        try:
            action = next(actions)
        except StopIteration as stop:
            return stop.value
        if STATE is not None:
            STATE.observe(action)
        yield action
