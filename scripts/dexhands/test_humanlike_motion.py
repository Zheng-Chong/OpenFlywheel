"""CPU tests for human-like reach-to-grasp motion (scripts/dexhands/humanlike_motion.py) and its Wuji wiring."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.dexhands import humanlike_motion as hm, pour_beans_sharpa as pbs, x_anything_wuji as xaw

START = np.array([0.18, -0.55, 1.05])
HOVER = np.array([0.10, -0.35, 1.02])
PRE = np.array([0.10, -0.35, 0.89])
APP = np.array([-1.0, 0.0, 0.0])
GRIP = PRE + 0.055 * APP


def test_motion_profile_env(monkeypatch):
    monkeypatch.delenv(hm.MOTION_ENV, raising=False)
    assert hm.motion_profile() == "humanlike"
    monkeypatch.setenv(hm.MOTION_ENV, "legacy")
    assert hm.motion_profile() == "legacy"
    assert xaw.episode_style(np.zeros(3), np.ones(3)) is None
    monkeypatch.setenv(hm.MOTION_ENV, " Legacy ")
    assert hm.motion_profile() == "legacy"
    monkeypatch.setenv(hm.MOTION_ENV, "anything-else")
    with pytest.raises(ValueError, match="humanlike"):
        hm.motion_profile()


def test_filler_spec_profiles_match():
    pytest.importorskip("scripts.cluster.filler_spec")
    from scripts.cluster import filler_spec

    assert filler_spec.MOTION_PROFILES == hm.PROFILES


def _run_batch(tmp_path, argv, spawned):
    import json
    from pathlib import Path
    import sys
    from unittest.mock import patch

    from scripts.datagen import run_batch

    seed_dir = tmp_path / "out" / "raw" / "seed100"

    class _Proc:
        pid, returncode = 4321, 0

        def poll(self):
            return 0

    def _popen(cmd, **kwargs):
        spawned.append(kwargs["env"][hm.MOTION_ENV])
        (seed_dir / "episode_000001.json").write_text(json.dumps({"accepted": True}))
        return _Proc()

    def _make_shards(_args):
        seed_dir.mkdir(parents=True, exist_ok=True)
        (seed_dir / "episode_000000.json").write_text(json.dumps({"accepted": True}))
        return []

    with (
        patch.object(run_batch, "expert_version", return_value=None),
        patch.object(run_batch, "code_revision", return_value={"commit": "abc", "dirty": False}),
        patch.object(run_batch, "make_shards", side_effect=_make_shards),
        patch.object(run_batch, "source_hashes", return_value={}),
        patch.object(run_batch, "asset_hashes", return_value={}),
        patch.object(run_batch, "layout_files", return_value=[Path("a_0.json"), Path("a_1.json")]),
        patch.object(
            run_batch,
            "load_yaml",
            return_value={"config_name": "g1d", "config": {"sim": "s"}, "observation": {"collect_freq": 30}},
        ),
        patch.object(run_batch.time, "sleep", lambda s: None),
        patch.object(run_batch.subprocess, "Popen", side_effect=_popen),
        patch.object(sys, "argv", ["run_batch.py", "--output", str(tmp_path / "out"), *argv]),
    ):
        run_batch.main()
    (seed_dir / "episode_000001.json").unlink()
    return json.loads((tmp_path / "out" / "collection_config.json").read_text())


def test_run_batch_pins_motion_profile_across_resume(tmp_path, monkeypatch):
    monkeypatch.delenv(hm.MOTION_ENV, raising=False)
    spawned: list[str] = []
    new_run = [
        "--task",
        "g1d_pick_anything",
        "--plugin",
        "g1d_pick_anything_wuji_hand2_1",
        "--env-cfg",
        "g1d_office_wuji_hand2_1_with_glove_x_anything_wb",
        "--candidates",
        "0",
        "--shards",
        "100",
        "--target",
        "2",
        "--motion-profile",
        "legacy",
    ]
    assert _run_batch(tmp_path, new_run, spawned)["motion_profile"] == "legacy"
    # A resume under a different environment keeps the pinned profile for the workers.
    monkeypatch.setenv(hm.MOTION_ENV, "humanlike")
    assert _run_batch(tmp_path, ["--resume"], spawned)["motion_profile"] == "legacy"
    assert spawned == ["legacy", "legacy"]
    with pytest.raises(SystemExit):
        _run_batch(tmp_path, ["--resume", "--motion-profile", "humanlike"], spawned)


@pytest.mark.parametrize("peak", [0.38, 0.42, 0.46])
def test_reach_time_law_monotone_and_peaks_early(peak):
    s = hm.reach_time_law(100, peak)
    assert s[-1] == pytest.approx(1.0)
    assert np.all(np.diff(s) >= -1e-12)
    v = np.diff(np.r_[0.0, s])
    t_peak = (int(np.argmax(v)) + 1) / 100
    assert t_peak < 0.5
    assert abs(t_peak - peak) < 0.08
    # starts and ends gently (minimum-jerk boundary conditions)
    assert v[0] < 0.1 * v.max() and v[-1] < 0.1 * v.max()


def test_reach_steps_grows_with_distance_and_is_clipped():
    assert hm.reach_steps(0.05) == 70
    assert hm.reach_steps(2.0) == 120
    assert hm.reach_steps(0.20) < hm.reach_steps(0.40)
    fast = hm.MotionStyle(duration_scale=0.9)
    assert hm.reach_steps(0.4, fast) < hm.reach_steps(0.4)


def test_grasp_reach_path_keeps_straight_slide_and_stays_above_pre():
    style = hm.MotionStyle(hover_radius=0.06)
    path = hm.grasp_reach_path(START, HOVER, PRE, GRIP, style)
    np.testing.assert_allclose(path.point(0.0), START, atol=1e-9)
    np.testing.assert_allclose(path.point(1.0), GRIP, atol=1e-9)
    slide_pt = path.point(path.slide_start)
    # the slide starts at most the pre-grasp corner radius past the pre-grasp point, on the approach line
    assert 0.0 < float(np.dot(slide_pt - PRE, APP)) <= 0.02 + 1e-9
    for s in np.linspace(path.slide_start, 1.0, 20):
        off = path.point(s) - GRIP
        assert np.linalg.norm(np.cross(off, APP)) < 1e-9
    # rounded corners never dip below the lowest original waypoint (table side)
    zs = [path.point(s)[2] for s in np.linspace(0.0, 1.0, 400)]
    assert min(zs) >= min(PRE[2], GRIP[2]) - 1e-9
    # corner cutting at the hover waypoint is bounded by the radius
    d_hover = min(np.linalg.norm(path.point(s) - HOVER) for s in np.linspace(0.0, 1.0, 2000))
    assert 0.0 < d_hover <= 0.06


def test_reach_path_degenerate_waypoints():
    path = hm.ReachPath([PRE, PRE, PRE, GRIP], [0.05, 0.02])
    np.testing.assert_allclose(path.point(1.0), GRIP)
    assert path.slide_start == pytest.approx(0.0)
    still = hm.ReachPath([GRIP, GRIP], [])
    np.testing.assert_allclose(still.point(0.5), GRIP)


def test_aperture_profile_opens_active_joints_and_lands_on_preshape():
    lim = xaw.default_wuji_limits("left")
    _, q_pre, _, q_closed = xaw.primitive_hand_poses("tripod_pinch", 0.025, lim)
    q_open = xaw.clip_wuji_hand(xaw.OPEN_POSE, lim)
    style = hm.MotionStyle(mga_gain=0.4, mga_time=0.6)
    h0 = q_open.copy()
    f = hm.aperture_profile(h0, q_pre, q_closed, q_open, style)
    np.testing.assert_allclose(f(0.0), h0)
    np.testing.assert_allclose(f(1.0), q_pre, atol=1e-12)
    active = np.abs(q_closed - q_pre) > 1e-3
    passive = ~active
    assert active.any() and passive.any()  # tucked ring / pinky are passive for tripod_pinch
    np.testing.assert_allclose(f(0.5)[passive], q_pre[passive], atol=1e-12)
    np.testing.assert_allclose(f(0.8)[passive], q_pre[passive], atol=1e-12)
    q_mga = f(0.6)
    np.testing.assert_allclose(q_mga[active], q_pre[active] + 0.4 * (q_open[active] - q_pre[active]), atol=1e-12)


def test_closure_profile_thumb_leads_and_ends_at_goal():
    q0 = np.zeros(20)
    q1 = np.linspace(0.2, 1.2, 20)
    seq = hm.closure_profile(q0, q1, thumb_joints=4, n=40, thumb_lead=0.35)
    assert len(seq) == 40
    np.testing.assert_allclose(seq[-1], q1)
    i_lead = int(0.35 * 40) - 1
    assert np.all(seq[i_lead][:4] > 0.0)
    np.testing.assert_allclose(seq[i_lead][4:], 0.0)
    # thumb finishes before the fingers do
    i_thumb_done = next(i for i, q in enumerate(seq) if np.allclose(q[:4], q1[:4]))
    assert i_thumb_done < 39
    together = hm.closure_profile(q0, q1, thumb_joints=0, n=10)
    u = (together[4] - q0) / (q1 - q0)
    assert np.allclose(u, u[0])


def test_lift_offset_vertical_first_then_toward_body():
    d = np.array([0.0, -1.0])
    np.testing.assert_allclose(hm.lift_offset(0.0, 0.12, d, 0.015), 0.0)
    early = hm.lift_offset(0.3, 0.12, d, 0.015)
    assert early[2] > 0.0 and np.allclose(early[:2], 0.0)
    np.testing.assert_allclose(hm.lift_offset(1.0, 0.12, d, 0.015), [0.0, -0.015, 0.12])


def test_sample_style_deterministic_and_in_range():
    seed = hm.episode_seed(np.array([0.1, -0.4, 0.8]), np.array([0.05, 0.05, 0.12]))
    assert seed == hm.episode_seed(np.array([0.1, -0.4, 0.8]), np.array([0.05, 0.05, 0.12]))
    a, b = hm.sample_style(seed), hm.sample_style(seed)
    assert a == b
    styles = [hm.sample_style(s) for s in range(50)]
    assert len({st.duration_scale for st in styles}) == 50
    for st in styles:
        assert 0.90 <= st.duration_scale <= 1.12
        assert 0.38 <= st.peak_frac <= 0.46
        assert 0.40 <= st.lift_column_share <= 0.60
    assert set(a.as_dict()) == {f for f in hm.MotionStyle.__dataclass_fields__}


class _FakeArm:
    def __init__(self, arm_key, grip_key, point, moves=True):
        self.arm_key = arm_key
        self.grip_key = grip_key
        self.hand_limits = xaw.default_wuji_limits("left")
        self.point = np.asarray(point, dtype=float)
        self.rot = Rotation.identity()
        self.moves = moves
        self.targets = []

    def grasp_point(self):
        return self.point.copy()

    def pose(self):
        return self.point.copy(), self.rot

    def root(self):
        return np.array([0.0, -0.73, 0.0])

    def ik(self, point, rot_t, smooth=False):
        self.targets.append((np.asarray(point, dtype=float).copy(), rot_t))
        if self.moves:
            self.point = np.asarray(point, dtype=float).copy()
            self.rot = rot_t
        return np.r_[point, rot_t.as_rotvec(), 0.0]


class _FakeSess:
    def __init__(self, arms):
        self.arms = arms
        self.q = {a.arm_key: np.zeros(7) for a in arms}
        self.h = {a.grip_key: np.zeros(20) for a in arms}
        self.arm_limits = {}
        self.cur_waist = np.array([0.0, 0.30])
        self.cur_lift = np.array([0.05])
        self.log = []

    def emit(self, q_map=None, h_map=None, waist=None, lift=None, loaded=None):
        for k, v in (q_map or {}).items():
            self.q[k] = np.asarray(v, dtype=float).copy()
        for k, v in (h_map or {}).items():
            self.h[k] = np.asarray(v, dtype=float).copy()
        if waist is not None:
            self.cur_waist = np.asarray(waist, dtype=float).copy()
        if lift is not None:
            self.cur_lift = np.asarray(lift, dtype=float).reshape(1).copy()
        self.log.append(
            {"h": {k: v.copy() for k, v in self.h.items()}, "lift": float(self.cur_lift[0]), "q": dict(self.q)}
        )
        yield self.log[-1]

    def move_arm(self, idx, target_pos, target_rot, hand_q=None, waist=None, lift=None, steps=None, loaded=False):
        self.arms[idx].targets.append((np.asarray(target_pos, dtype=float).copy(), target_rot))
        yield {"phase": "arm_fallback"}


def test_reach_to_grasp_is_one_continuous_movement_with_coupled_aperture():
    active = _FakeArm("left_arm_joint_state", "left_ee_joint_state", START)
    idle = _FakeArm("right_arm_joint_state", "right_ee_joint_state", np.array([0.3, -0.5, 0.9]))
    sess = _FakeSess([active, idle])
    lim = active.hand_limits
    _, q_pre, _, q_closed = xaw.primitive_hand_poses("power_wrap", 0.03, lim)
    q_open = xaw.clip_wuji_hand(xaw.OPEN_POSE, lim)
    rot = Rotation.from_euler("z", 40, degrees=True)
    style = hm.MotionStyle()
    out = list(
        xaw._WujiWholeBodySession.reach_to_grasp(
            sess, 0, HOVER, PRE, GRIP, rot, q_pre, q_closed, q_open, style, idle_idx=1
        )
    )
    pts = np.array([p for p, _ in active.targets])
    assert len(out) == len(pts) >= 70
    np.testing.assert_allclose(pts[-1], GRIP, atol=1e-9)
    speed = np.linalg.norm(np.diff(np.vstack([START, pts]), axis=0), axis=1)
    # no stop at the hover or pre-grasp waypoints: speed stays positive until arrival
    assert np.all(speed[:-1] > 1e-6)
    # orientation and preshape are complete once the straight slide begins
    path = hm.grasp_reach_path(START, HOVER, PRE, GRIP, style)
    slide = [i for i, p in enumerate(pts) if np.linalg.norm(np.cross(p - GRIP, APP)) < 1e-9]
    assert len(slide) >= 5
    for i in slide:
        assert (active.targets[i][1] * rot.inv()).magnitude() < 1e-9
        np.testing.assert_allclose(sess.log[i]["h"]["left_ee_joint_state"], q_pre, atol=1e-9)
    assert path.slide_start < 1.0
    # the hand is wider than the preshape mid-transport (maximum grip aperture) on closing joints
    act = np.abs(q_closed - q_pre) > 1e-3
    mid = sess.log[len(out) // 3]["h"]["left_ee_joint_state"]
    assert np.sum(np.abs(mid[act] - q_open[act])) < np.sum(np.abs(q_pre[act] - q_open[act]))
    # the idle arm is parked during the reach, not in a separate stage
    np.testing.assert_allclose(sess.q["right_arm_joint_state"], xaw.idle_arm_park_q("right"), atol=1e-9)


def test_humanlike_lift_moves_column_and_arm_together():
    arm = _FakeArm("left_arm_joint_state", "left_ee_joint_state", GRIP)
    sess = _FakeSess([arm])
    style = hm.MotionStyle(lift_column_share=0.5, lift_retract=0.015)
    lifts = []
    for step in xaw._humanlike_lift(sess, 0, Rotation.identity(), np.array([0.0, 0.16]), np.array([0.05]), 0.12, style):
        lifts.append(step["lift"])
    assert len(lifts) >= 34
    assert lifts[-1] == pytest.approx(0.05 + 0.06)
    assert np.all(np.diff(lifts) >= -1e-12)
    np.testing.assert_allclose(sess.cur_waist, [0.0, 0.16])
    final = arm.targets[-1][0]
    d = np.array([0.0, -0.73]) - GRIP[:2]
    d /= np.linalg.norm(d)
    np.testing.assert_allclose(final, GRIP + np.r_[0.015 * d, 0.12], atol=1e-9)
    assert len(arm.targets) == len(lifts)  # no fallback needed when the hand followed


def test_humanlike_lift_finishes_with_arm_when_hand_does_not_rise():
    arm = _FakeArm("left_arm_joint_state", "left_ee_joint_state", GRIP, moves=False)
    sess = _FakeSess([arm])
    top = float(pbs.LIFT_LIMITS[0, 1])
    sess.cur_lift = np.array([top])
    out = list(
        xaw._humanlike_lift(
            sess, 0, Rotation.identity(), np.array([0.0, 0.16]), np.array([top]), 0.12, hm.MotionStyle()
        )
    )
    assert out[-1] == {"phase": "arm_fallback"}
    np.testing.assert_allclose(arm.targets[-1][0][2], GRIP[2] + 0.12, atol=1e-9)
