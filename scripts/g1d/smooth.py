"""Jerk-limited command streams for scripted G1-D experts, and the motion statistics that show the difference.

An expert yields one action dict a 30 Hz control step ({"left_arm_joint_state": [...], "lift_joint_state": [...],
...}). Waypoints joined by separate smoothsteps, IK solved from the measured joints every step, a hand switching
between closing stages, the waist or column starting at full rate: each of these is a jump in velocity or
acceleration that the robot (and the film) shows as a twitch. `SmoothFilter` passes every key through a third-order
follower: each joint moves toward its commanded value with its velocity, acceleration and jerk bounded (per key
pattern, LIMITS), braking in time so it stops on the value instead of overshooting. The output is smooth whatever the
input does; it lags a sharp input by a few steps, which closed-loop experts absorb (they re-plan from the measured
state).

    from scripts.g1d import smooth
    filt = smooth.SmoothFilter()                  # or SmoothFilter(limits={...}) per key pattern
    for action in smooth.stream(expert_actions(env), filt):
        env.take_action(action)

`stream` also drains the filter after the expert's last action, until every joint has come to rest.
`python scripts/g1d/smooth.py <trace.npz> [...]` prints the statistics of recorded traces (`Trace`).
"""

import fnmatch
import json
from pathlib import Path
import sys

import numpy as np

DT = 1 / 30
# key pattern: (velocity, acceleration, jerk) limits per joint, units/s^k (rad or m), optionally the follower's own
# (KP, KV) after them. Arms: the 0.78 rad/s real-speed
# cap of the Sharpa / Dex1 experts; hands as fast as the finger rate limiter already allows; waist and column as their
# experts' caps (pour_beans_sharpa WAIST_VMAX, LIFT_VMAX), all with 0.3-0.5 s to reach full speed.
LIMITS = {
    # arms: the experts steer by IK from the measured joints, so the follower stays fast (~0.12 s behind; KV dt < 1
    # keeps the discrete follower from ringing) and only takes the corners off: 6 rad/s^2, 120 rad/s^3 (unfiltered
    # segment joins and IK corrections reached 25 and 1100, Slurm 15618 / 15619)
    "*arm_joint_state": (0.78, 6.0, 120.0, 8.0, 20.0),
    "*hand_joint_state": (3.0, 15.0, 150.0),
    "*ee_joint_state": (3.0, 15.0, 150.0),  # hand joints (Sharpa Wave 22, Dex1 1) under their action key
    "*gripper*": (2.0, 12.0, 120.0),
    "waist_joint_state": (0.35, 1.0, 10.0),
    # Lift column real-robot sysid max speed 0.077 m/s (AgvClient.HeightAdjust 76.5 mm/s).
    "lift_joint_state": (0.077, 0.3, 3.0),
    # Mobile chassis [vx, vyaw] command slew limits matched to real G1-D sysid accel (0.35 m/s^2, 1.8 rad/s^2).
    "base_velocity": ((0.35, 1.8), (1.2, 6.0), (8.0, 40.0)),
}
# near the command the follower is linear, x'' = KV (KP e - x'): 5.5 rad/s, damping 0.9 (no chatter round the command)
KP, KV = 3.0, 10.0
FF_ALPHA = 0.3  # low-pass of the command's velocity fed forward
REST_TOL = 1e-4  # a joint within this of its command, at under this speed, is at rest


def limits_for(key, limits=LIMITS):
    for pattern, lim in limits.items():
        if fnmatch.fnmatch(key, pattern):
            return lim
    return None


class SmoothFilter:
    """Per action key and joint: x follows the command c with |v| <= vmax, |a| <= amax, |da/dt| <= jmax. The velocity
    wanted is the braking curve sign(e) min(vmax, sqrt(2 amax' |e|), KP |e|) with amax' = amax / 2, so a jerk-limited
    deceleration still fits, and linear near the command; keys without limits pass through."""

    def __init__(self, limits=None, dt=DT, bounds=None, passthrough=None):
        """`bounds`: {key: (low, high) arrays}, the joints' limits the output stays inside (a follower brushing past a
        command at a limit would leave it, and the env rejects hand commands outside theirs). `passthrough`: a set of
        keys, read live, passed unfiltered for now; each restarts at rest on its last command when it leaves."""
        self.limits, self.dt = dict(LIMITS if limits is None else limits), dt
        self.passthrough = set() if passthrough is None else passthrough
        self.bounds = {k: (np.asarray(lo, float), np.asarray(hi, float)) for k, (lo, hi) in (bounds or {}).items()}
        self.x, self.v, self.a, self.cmd, self.prev, self.ff, self.last = {}, {}, {}, {}, {}, {}, {}

    def __call__(self, action):
        self.last = dict(action)
        out = dict(action)
        for key, value in action.items():
            lim = limits_for(key, self.limits)
            if lim is None:
                continue
            c = np.asarray(value, dtype=float)
            if key not in self.x or key in self.passthrough:
                self.x[key], self.v[key], self.a[key] = c.copy(), np.zeros_like(c), np.zeros_like(c)
                self.prev[key], self.ff[key] = c, np.zeros_like(c)
            self.cmd[key] = c
            if key in self.passthrough:
                continue
            out[key] = self._step(key, c, lim).tolist()
        return out

    def _step(self, key, c, lim):
        vmax, amax, jmax = (np.asarray(v, dtype=float) for v in lim[:3])
        kp, kv = lim[3:5] if len(lim) >= 5 else (KP, KV)
        dt, x, v, a = self.dt, self.x[key], self.v[key], self.a[key]
        e = c - x
        # the command's own (low-passed) velocity fed forward: a steady ramp is followed without the KP lag
        ff = self.ff[key] = self.ff.get(key, np.zeros_like(c)) * (1 - FF_ALPHA) + FF_ALPHA * (c - self.prev[key]) / dt
        self.prev[key] = c
        brake = np.minimum(np.sqrt(amax * np.abs(e)), kp * np.abs(e))
        v_want = np.clip(ff + np.sign(e) * brake, -vmax, vmax)
        # the velocity the acceleration still adds while the jerk limit winds it down counts as already gained
        a_want = np.clip(kv * (v_want - v - a * np.abs(a) / (2 * jmax)), -amax, amax)
        a = a + np.clip(a_want - a, -jmax * dt, jmax * dt)
        v = v + a * dt
        x = x + v * dt
        if key in self.bounds:
            lo, hi = self.bounds[key]
            out = (x < lo) | (x > hi)
            x, v, a = np.clip(x, lo, hi), np.where(out, 0.0, v), np.where(out, 0.0, a)
        self.x[key], self.v[key], self.a[key] = x, v, a
        return x

    def at_rest(self):
        return all(
            np.abs(self.cmd[k] - self.x[k]).max() < REST_TOL * 10 and np.abs(self.v[k]).max() < REST_TOL * 30
            for k in self.x
        )

    def drain(self, max_steps=90):
        """Actions holding the last commands until the filter has brought every joint to rest on them."""
        for _ in range(max_steps):
            if self.at_rest():
                return
            yield self(dict(self.last))


def stream(actions, filt=None):
    """The actions of an expert through `filt` (a new SmoothFilter by default), then its drain. An expert's return
    value (StopIteration.value) is passed on."""
    filt = filt or SmoothFilter()
    actions = iter(actions)
    while True:
        try:
            action = next(actions)
        except StopIteration as stop:
            yield from filt.drain()
            return stop.value
        yield filt(action)


class Trace:
    """Per control step: the commanded action and named measurements (arrays), saved as npz for `stats`."""

    def __init__(self):
        self.rows = []

    def add(self, action, **measured):
        self.rows.append(
            {f"cmd/{k}": np.asarray(v, float) for k, v in action.items() if np.ndim(v) <= 1 and _numeric(v)}
            | {f"meas/{k}": np.asarray(v, float) for k, v in measured.items()}
        )

    def save(self, path):
        keys = sorted({k for r in self.rows for k in r})
        arrays = {}
        for k in keys:
            vals = [r.get(k) for r in self.rows]
            if any(v is None for v in vals) or len({np.shape(v) for v in vals}) != 1:
                continue
            arrays[k] = np.stack(vals)
        np.savez_compressed(path, **arrays)


def _numeric(v):
    try:
        np.asarray(v, float)
        return True
    except (TypeError, ValueError):
        return False


def derivatives(x, dt=DT):
    """Velocity, acceleration, jerk of a (steps, n) series by finite differences."""
    x = np.asarray(x, float).reshape(len(x), -1)
    v = np.diff(x, axis=0) / dt
    a = np.diff(v, axis=0) / dt
    j = np.diff(a, axis=0) / dt
    return v, a, j


def stats(series, dt=DT, spike=None):
    """{max |v|, max |a|, max |j|, p99 |j|, steps where |a| > spike} of a (steps, n) series."""
    v, a, j = derivatives(series, dt)
    out = {
        "v_max": float(np.abs(v).max()) if v.size else 0.0,
        "a_max": float(np.abs(a).max()) if a.size else 0.0,
        "j_max": float(np.abs(j).max()) if j.size else 0.0,
        "j_p99": float(np.percentile(np.abs(j).max(axis=1), 99)) if j.size else 0.0,
    }
    if spike is not None and a.size:
        out["spikes"] = [int(i) + 1 for i in np.flatnonzero(np.abs(a).max(axis=1) > spike)]
    return out


def report(path, spike=None):
    data = np.load(path)
    return {k: stats(data[k], spike=spike) for k in data.files if data[k].ndim == 2 and len(data[k]) > 3}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(Path(p).name, json.dumps(report(p), indent=1))
