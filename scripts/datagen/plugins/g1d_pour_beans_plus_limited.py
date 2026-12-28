"""scripts/datagen plugin for g1d_pour_beans_plus: the plus_v3 expert and acceptance (g1d_pour_beans_plus_v3.py) at the
real G1-D's motion limits (scripted_demo.Limiter: joint speed, joint-limit margin, gripper rate), as the block, pick
and open experts are collected; scripted_demo.LIMITED only limits the demo runs.

Each expert command is sent through the Limiter until the arms and grippers have reached it, and only then does the
script take its next step: the script waits for the slower real arm instead of running ahead of it. Only limiting
the commands let the script run ahead: its mid-air settle waits at most C2C_SETTLE actions, and the source cup met
the still-arriving target cup at the handover (2026-11-18 probe). High-fill pours have a 60 s limit.
grip_command, which the audit checks, records the gripper command sent. phase (T, 2) records per frame the expert's
step (left, right arm; indices into cup_to_cup_phases.C2C_PHASES, which the sidecar lists as phases) of the command
being sent, hold over the TAIL: sub-task and skill labels taken as the data is collected (v7 on; not in the audit).
Collect with --plugin g1d_pour_beans_plus_limited.
"""

import math

import numpy as np

from scripts.datagen.plugins import g1d_pour_beans_plus_v2 as v2, g1d_pour_beans_plus_v3 as v3
from scripts.datagen.plugins.g1d_pour_beans_plus_v3 import ACCEPTANCE  # noqa: F401 (experts.py follows the import)
from scripts.g1d import cup_to_cup_phases as phases, scripted_demo as demo

TASK, HOLD, LABELS = v3.TASK, v3.HOLD, v3.LABELS
STEP_LIM = 1800  # 60 s: accommodates 90%-filled large cups pouring to 85% at real arm speed
RECORD_TO_END, TAIL, OPEN, IN_B = v3.RECORD_TO_END, v3.TAIL, v3.OPEN, v3.IN_B
EMPTY_ARM_SCALE = 2.0  # empty-handed approach/retract may move up to 2x REAL_ARM_VMAX (1.6 rad/s)
audit = v3.audit


def sync_steps(limiter, action):
    """Yield n >= 1 synchronized substeps for `action` so every loaded arm joint stays within `limiter.dq_max`
    (empty-handed arms with gripper open before and after may move up to `EMPTY_ARM_SCALE * limiter.dq_max`), every
    gripper within `demo.REAL_GRIP_RATE`, and (when present) waist/lift body joints within `limiter.body_dq_max`
    without faster joints freezing on alternating frames (eliminates 15 Hz stop-and-go stutter)."""
    targets = {}
    ratios = [1.0]
    for a in limiter.arms:
        empty = False
        if a.grip_key in action:
            g = float(np.asarray(action[a.grip_key], dtype=float).reshape(-1)[0])
            prev = limiter.grip.get(a.grip_key, g)
            targets[a.grip_key] = g
            limiter.asked_grip = max(limiter.asked_grip, abs(g - prev))
            ratios.append(abs(g - prev) / demo.REAL_GRIP_RATE)
            empty = prev > OPEN and g > OPEN
        if a.arm_key in action:
            q = np.clip(np.asarray(action[a.arm_key], dtype=float), *limiter.lim[a.arm_key].T)
            targets[a.arm_key] = q
            step = q - limiter.q[a.arm_key]
            limiter.asked = max(limiter.asked, float(np.abs(step).max()))
            dq_cap = limiter.dq_max * (EMPTY_ARM_SCALE if empty else 1.0)
            ratios.append(float(np.abs(step).max() / dq_cap))
    body_targets = {}
    for key in demo.BODY_KEYS:
        if key in action:
            lim = limiter.lim.get(key, demo.WAIST_URDF_LIMITS if key == "waist_joint_state" else demo.LIFT_URDF_LIMITS)
            tgt = np.clip(np.asarray(action[key], dtype=float).reshape(-1), *lim.T)
            prev = limiter.body.get(key, tgt.copy())
            step = tgt - prev
            dq_cap = limiter.body_dq_max[key]
            if key == "waist_joint_state":
                limiter.asked_waist = max(limiter.asked_waist, float(np.abs(step).max()))
            else:
                limiter.asked_lift = max(limiter.asked_lift, float(np.abs(step).max()))
            body_targets[key] = (prev.copy(), tgt)
            ratios.append(float(np.abs(step).max() / dq_cap))
    n = max(1, int(math.ceil(max(ratios) - 1e-9)))
    q0 = {a.arm_key: limiter.q[a.arm_key].copy() for a in limiter.arms if a.arm_key in targets}
    g0 = {a.grip_key: limiter.grip.get(a.grip_key, targets[a.grip_key]) for a in limiter.arms if a.grip_key in targets}
    for k in range(1, n + 1):
        frac = k / n
        out = dict(action)
        for a in limiter.arms:
            if a.arm_key in targets:
                cur = q0[a.arm_key] + (targets[a.arm_key] - q0[a.arm_key]) * frac
                limiter.q[a.arm_key] = cur
                out[a.arm_key] = cur
            if a.grip_key in targets:
                cur_g = g0[a.grip_key] + (targets[a.grip_key] - g0[a.grip_key]) * frac
                limiter.grip[a.grip_key] = cur_g
                out[a.grip_key] = [cur_g]
        for key, (b0, b1) in body_targets.items():
            cur_b = b0 + (b1 - b0) * frac
            limiter.body[key] = cur_b
            out[key] = cur_b.tolist()
        yield out


class Episode(v3.Episode):
    def __init__(self, env):
        super().__init__(env)
        self.history["phase"] = []

    def actions(self):
        limiter = demo.Limiter(self.env)
        for action in super().actions():
            for sent in sync_steps(limiter, action):
                self.grip = np.array([float(np.asarray(sent[k]).reshape(-1)[0]) for k in v2.gripper_keys(sent)])
                yield sent
        self.phase.update(dict.fromkeys(self.phase, "hold"))

    def step(self):
        settled = super().step()
        self.history["phase"].append(
            np.array([phases.C2C_PHASES.index(self.phase[k]) for k in sorted(self.phase)], np.int8)
        )
        return settled

    def summary(self):
        return dict(super().summary(), phases=list(phases.C2C_PHASES))
