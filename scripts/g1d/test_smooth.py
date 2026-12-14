"""CPU tests of scripts/g1d/smooth.py: the filter's limits, settling and pass-through."""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.g1d import smooth  # noqa: E402

ARM = "left_arm_joint_state"


def run(commands, key=ARM):
    filt = smooth.SmoothFilter()
    out = [filt({key: c, "other": 1})[key] for c in commands]
    out += [a[key] for a in filt.drain(300)]
    return np.asarray(out), filt


def test_step_input_is_bounded_and_settles():
    cmds = [np.zeros(7)] * 5 + [np.r_[1.0, -0.5, np.zeros(5)]] * 200
    out, filt = run(cmds)
    vmax, amax, jmax = smooth.LIMITS["*arm_joint_state"][:3]
    v, a, j = smooth.derivatives(out)
    assert np.abs(v).max() <= vmax * 1.01  # the anticipation lets it brush the cap
    assert np.abs(a).max() <= amax + 1e-6
    assert np.abs(j).max() <= jmax + 1e-3
    assert np.allclose(out[-1], cmds[-1], atol=1e-3) and filt.at_rest()
    assert out[:, 0].max() < 1.0 + 0.02  # no more than 2 cm / 0.02 rad overshoot


def test_jittery_input_is_smoothed():
    rng = np.random.default_rng(0)
    t = np.arange(300) * smooth.DT
    cmds = [np.full(7, 0.3 * np.sin(t_)) + rng.normal(0, 0.01, 7) for t_ in t]
    out, _ = run(cmds)
    raw = smooth.stats(np.asarray(cmds))
    filtered = smooth.stats(out)
    assert filtered["j_max"] < raw["j_max"] / 5
    assert np.abs(out[: len(cmds)] - np.asarray(cmds)).max() < 0.08  # tracks the 0.3 rad/s sine under 1 cm noise


def test_passthrough_and_stream_return():
    def gen():
        yield {ARM: [0.0] * 7, "flag": True}
        yield {ARM: [0.1] * 7, "flag": False}
        return "done"

    got = []
    s = smooth.stream(gen())
    try:
        while True:
            got.append(next(s))
    except StopIteration as stop:
        assert stop.value == "done"
    assert got[0]["flag"] is True and got[1]["flag"] is False
    assert len(got) > 2 and abs(got[-1][ARM][0] - 0.1) < 1e-3


def test_passthrough_keys_skip_the_filter_and_restart_at_rest():
    keys = set()
    filt = smooth.SmoothFilter(passthrough=keys)
    filt({ARM: np.zeros(7)})
    keys.add(ARM)
    assert np.allclose(filt({ARM: np.full(7, 0.5)})[ARM], 0.5)
    keys.clear()
    out = filt({ARM: np.full(7, 0.6)})[ARM]
    assert 0.5 <= out[0] < 0.6 and np.allclose(filt.v[ARM], filt.a[ARM] * smooth.DT)


def test_trace_roundtrip(tmp_path):
    tr = smooth.Trace()
    for i in range(10):
        tr.add({ARM: [i * 0.01] * 7, "name": "x"}, left_tip=[i * 0.001, 0, 0])
    tr.save(tmp_path / "t.npz")
    rep = smooth.report(tmp_path / "t.npz")
    assert {"cmd/" + ARM, "meas/left_tip"} <= set(rep)
    assert abs(rep["cmd/" + ARM]["v_max"] - 0.3) < 1e-9


def test_body_sysid_smooth_limits():
    # Lift column speed stays within real G1-D 0.077 m/s
    lift_cmds = [np.array([0.0])] * 5 + [np.array([0.2])] * 150
    lift_out, _ = run(lift_cmds, key="lift_joint_state")
    lift_v, _, _ = smooth.derivatives(lift_out)
    assert np.abs(lift_v).max() <= 0.077 * 1.01
    # Base velocity per-axis slew respects real G1-D linear (0.35 m/s^2) and angular (1.8 rad/s^2) accel
    base_cmds = [np.array([0.0, 0.0])] * 5 + [np.array([0.5, 0.5])] * 120
    base_out, _ = run(base_cmds, key="base_velocity")
    base_a, _, _ = smooth.derivatives(base_out)
    assert np.abs(base_a[:, 0]).max() <= 0.35 * 1.01
    assert np.abs(base_a[:, 1]).max() <= 1.8 * 1.01
