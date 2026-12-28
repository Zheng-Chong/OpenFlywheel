"""CPU unit tests for G1-D Wuji Hand 2.1 (with glove) OpenFlywheel-Blocks Phase 0."""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from scripts.datagen import dexhand_policy, early_abort, motion
from scripts.dexhands import block_pattern_demo as bpd, blocks_wuji, closed_loop_primitives as clp
from scripts.g1d import scripted_demo as sd

ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = ROOT / "real2sim" / "robot" / "g1d_wuji_hand2_1_with_glove" / "model_contract.json"


def _load_camera_pose():
    """Import real `env.camera_manager.camera_pose`, stubbing heavy sim deps only when absent on CPU."""
    try:
        return importlib.import_module("env.camera_manager.camera_pose")
    except ModuleNotFoundError:
        stubs: dict[str, ModuleType] = {}
        for mod_name in ("omegaconf", "torch", "utils", "utils.rotations"):
            if mod_name not in sys.modules:
                stubs[mod_name] = ModuleType(mod_name)
        if "omegaconf" in stubs:
            stubs["omegaconf"].OmegaConf = SimpleNamespace()
        if "utils.rotations" in stubs:
            stubs["utils.rotations"].euler_angles_to_quat = lambda *a, **kw: None
        spec = importlib.util.spec_from_file_location(
            "_camera_pose_cpu_test", ROOT / "env" / "camera_manager" / "camera_pose.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, stubs):
            spec.loader.exec_module(mod)
        return mod


camera_pose = _load_camera_pose()


def _wuji_hand_limits(side: str = "left") -> np.ndarray:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    hand = contract["hands"][side]
    return np.array(
        [[float(hand["limits"][j]["lower"]), float(hand["limits"][j]["upper"])] for j in hand["joints"]],
        dtype=float,
    )


def _hand_openness(q: np.ndarray, lim: np.ndarray) -> float:
    q = np.asarray(q, dtype=float).reshape(-1)
    rest = np.clip(0.0, lim[:, 0], lim[:, 1])
    return float(1.0 - np.mean(np.abs(q - rest) / (lim[:, 1] - lim[:, 0])))


class TestStereoCameraLayoutOffset:
    def test_cam_head_right_inherits_cam_head_offset(self):
        head_off = {"pos": [0.02, -0.01, 0.03], "ori": [2.0, -3.0, 1.5]}
        offsets = [{"cam_head": head_off}]
        assert camera_pose.layout_offset(offsets, 0, "cam_head") == head_off
        assert camera_pose.layout_offset(offsets, 0, "cam_head_right") == head_off

    def test_cam_head_right_explicit_offset_not_overridden(self):
        head_off = {"pos": [0.02, 0.0, 0.0], "ori": [1.0, 0.0, 0.0]}
        right_off = {"pos": [0.05, 0.01, -0.02], "ori": [0.0, 2.0, 0.0]}
        offsets = [{"cam_head": head_off, "cam_head_right": right_off}]
        assert camera_pose.layout_offset(offsets, 0, "cam_head_right") == right_off

    def test_non_stereo_cameras_do_not_inherit_cam_head(self):
        offsets = [{"cam_head": {"pos": [0.02, 0.0, 0.0], "ori": [1.0, 0.0, 0.0]}}]
        assert camera_pose.layout_offset(offsets, 0, "cam_left_wrist") is None
        assert camera_pose.layout_offset(offsets, 0, "cam_third") is None

    def test_empty_or_out_of_bounds_returns_none(self):
        assert camera_pose.layout_offset(None, 0, "cam_head_right") is None
        assert camera_pose.layout_offset([], 0, "cam_head_right") is None
        assert camera_pose.layout_offset([None], 0, "cam_head_right") is None
        assert camera_pose.layout_offset([{"cam_head": {"pos": [1, 0, 0]}}], 1, "cam_head_right") is None
        assert camera_pose.layout_offset([{"cam_head": {"pos": [1, 0, 0]}}], -1, "cam_head_right") is None


class TestWujiHandLimiterAndOpenness:
    def _make_fake_arm(self, side: str, lim: np.ndarray):
        robot = SimpleNamespace(
            asset_name="g1d_wuji_hand2_1_with_glove",
            config_key=side,
            hand_limits=lambda: lim.copy(),
        )
        return SimpleNamespace(
            arm_key=f"{side}_arm_joint_state",
            grip_key=f"{side}_ee_joint_state",
            robot=robot,
        )

    def test_openness_wuji_open_below_threshold_and_release_reaches_one(self):
        lim = _wuji_hand_limits("left")
        _, opened = bpd.pinch_joints(
            SimpleNamespace(config_key="left", hand_limits=lambda: lim.copy()),
            bpd.WUJI,
        )
        rest = np.clip(0.0, lim[:, 0], lim[:, 1])
        assert _hand_openness(opened, lim) < 0.8
        assert _hand_openness(rest, lim) == pytest.approx(1.0)

    def test_20d_hand_limiter_enforces_real_grip_rate_and_zero_motion_violations(self):
        lim_l = _wuji_hand_limits("left")
        lim_r = _wuji_hand_limits("right")
        arm_l = self._make_fake_arm("left", lim_l)
        arm_r = self._make_fake_arm("right", lim_r)
        arms = [arm_l, arm_r]

        arm_lim = np.tile(np.array([[-2.0, 2.0]]), (7, 1))
        init_q = {a.arm_key: np.zeros(7) for a in arms}
        arm_limits = {a.arm_key: arm_lim.copy() for a in arms}
        hand_limits = {arm_l.grip_key: lim_l, arm_r.grip_key: lim_r}
        limiter = blocks_wuji.HandLimiter(arms, init_q, arm_limits, hand_limits)

        # Fake PinchRobot only needs .arms for hand_joints()
        fake_robot = object.__new__(blocks_wuji.WujiPinchRobot)
        fake_robot.arms = arms

        # Sharp scalar jumps: rest(0) -> open(1.0) -> closed(0.0) -> open(0.75) -> aside(1.0) -> release(2.0)
        scalar_seq = [1.0] * 15 + [0.0] * 15 + [0.75] * 5 + [1.0] * 5 + [2.0] * 15
        arm_targets = [np.full(7, 0.5 if i % 20 < 10 else -0.5) for i in range(len(scalar_seq))]
        recorded_actions = {k: [] for a in arms for k in (a.arm_key, a.grip_key)}

        last_expanded = None
        for g, q_tgt in zip(scalar_seq, arm_targets):
            raw = {
                arm_l.arm_key: q_tgt,
                arm_r.arm_key: np.zeros(7),
                arm_l.grip_key: [g],
                arm_r.grip_key: [1.0 if g < 2.0 else 2.0],
            }
            expanded = fake_robot.hand_joints(raw)
            last_expanded = expanded
            cmd = limiter(expanded)
            for k in recorded_actions:
                recorded_actions[k].append(np.asarray(cmd[k], dtype=float))

        assert last_expanded is not None
        for cmd in limiter.flush(last_expanded):
            for k in recorded_actions:
                recorded_actions[k].append(np.asarray(cmd[k], dtype=float))

        actions = {k: np.asarray(v, dtype=float) for k, v in recorded_actions.items()}
        # Build synthetic states starting from init_q / zeros and tracking actions
        states = {
            arm_l.arm_key: np.vstack([np.zeros((1, 7)), actions[arm_l.arm_key][:-1]]),
            arm_r.arm_key: np.vstack([np.zeros((1, 7)), actions[arm_r.arm_key][:-1]]),
            arm_l.grip_key: np.vstack([np.zeros((1, 20)), actions[arm_l.grip_key][:-1]]),
            arm_r.grip_key: np.vstack([np.zeros((1, 20)), actions[arm_r.grip_key][:-1]]),
        }
        # Verify 20D hand rate <= REAL_GRIP_RATE on every frame
        for gk in (arm_l.grip_key, arm_r.grip_key):
            diffs = np.abs(np.diff(actions[gk], axis=0))
            assert float(diffs.max()) <= sd.REAL_GRIP_RATE + 1e-9
        # Verify motion.summarize reports 0 violations
        summary = motion.summarize(
            states,
            actions,
            fps=30.0,
            arms=[arm_l.arm_key, arm_r.arm_key],
            limits=arm_limits,
        )
        assert summary["violations"] == [], summary["violations"]
        # Verify final frame has full openness >= 0.8 (converged to 0 rad)
        assert _hand_openness(actions[arm_l.grip_key][-1], lim_l) >= 0.8
        assert _hand_openness(actions[arm_r.grip_key][-1], lim_r) >= 0.8

    def test_finish_automatically_runs_release(self):
        fake_robot = object.__new__(blocks_wuji.WujiPinchRobot)
        fake_robot.arms = [
            SimpleNamespace(arm_key="left_arm_joint_state", grip_key="left_ee_joint_state"),
            SimpleNamespace(arm_key="right_arm_joint_state", grip_key="right_ee_joint_state"),
        ]
        fake_robot.hold = {a.arm_key: np.zeros(7) for a in fake_robot.arms}
        fake_robot.grip = {a.grip_key: [1.0] for a in fake_robot.arms}
        fake_robot.background = {"left_arm_joint_state": iter([np.ones(7), np.ones(7)])}
        fake_robot.step = 0

        steps = list(fake_robot.finish())
        assert len(steps) == 3 + bpd.REST_ACTIONS  # 2 bg + 1 bg-exhaust + REST_ACTIONS release
        assert steps[-1]["left_ee_joint_state"] == pytest.approx([2.0])
        assert steps[-1]["right_ee_joint_state"] == pytest.approx([2.0])

    def test_20d_hand_limiter_scales_step_proportionally_and_synchronously(self):
        lim_l = _wuji_hand_limits("left")
        arm_l = self._make_fake_arm("left", lim_l)
        arm_lim = np.tile(np.array([[-2.0, 2.0]]), (7, 1))
        init_h = np.zeros(20, dtype=float)
        # Construct target with mixed joint deltas (small and large within limits)
        target_h = np.clip(np.linspace(0.05, 0.90, 20), lim_l[:, 0], lim_l[:, 1])
        limiter = blocks_wuji.HandLimiter(
            [arm_l],
            {arm_l.arm_key: np.zeros(7)},
            {arm_l.arm_key: arm_lim},
            {arm_l.grip_key: lim_l},
            init_hand={arm_l.grip_key: init_h},
        )
        # Zero-step edge case: no NaN / ZeroDivisionError
        zero_cmd = limiter({arm_l.arm_key: np.zeros(7), arm_l.grip_key: init_h.tolist()})
        assert np.allclose(zero_cmd[arm_l.grip_key], init_h)

        # First step toward target_h must scale all 20 joints by the same ratio
        first = np.asarray(
            limiter({arm_l.arm_key: np.zeros(7), arm_l.grip_key: target_h.tolist()})[arm_l.grip_key],
            dtype=float,
        )
        expected_scale = blocks_wuji.HAND_RATE_MAX / float(np.abs(target_h - init_h).max())
        assert expected_scale < 1.0
        assert first == pytest.approx(init_h + (target_h - init_h) * expected_scale)
        assert float(np.abs(first - init_h).max()) == pytest.approx(blocks_wuji.HAND_RATE_MAX)

        # Every joint arrives at target_h on the exact same step (no early thumb/middle slam)
        prev = first
        reached_step = np.full(20, -1, dtype=int)
        for step_idx in range(2, 30):
            cur = np.asarray(
                limiter({arm_l.arm_key: np.zeros(7), arm_l.grip_key: target_h.tolist()})[arm_l.grip_key],
                dtype=float,
            )
            assert float(np.abs(cur - prev).max()) <= blocks_wuji.HAND_RATE_MAX + 1e-12
            newly_reached = (reached_step < 0) & np.isclose(cur, target_h, atol=1e-9)
            reached_step[newly_reached] = step_idx
            prev = cur
            if np.all(reached_step >= 0):
                break
        assert np.all(reached_step > 0)
        assert len(set(reached_step.tolist())) == 1


class TestWujiGeometryAndLiftGuard:
    @pytest.mark.parametrize(("side", "expected_dx"), [("left", -0.0012), ("right", 0.0012)])
    def test_wuji_geometry_offsets_point_in_top_rot(self, side, expected_dx):
        lim = _wuji_hand_limits(side)
        robot = SimpleNamespace(
            robot_file=str(CONTRACT_PATH.parent),
            config_key=side,
            asset_name="g1d_wuji_hand2_1_with_glove",
            hand_limits=lambda: lim.copy(),
        )
        base_geo = bpd.geometry(robot, blocks_wuji.WUJI_BLOCKS)
        wuji_geo = blocks_wuji.wuji_geometry(robot)
        ee_rot = sd.TOP_ROT * base_geo.frame.inv()
        delta_top = ee_rot.apply(wuji_geo.point - base_geo.point)
        assert delta_top == pytest.approx([expected_dx, 0.0, 0.0012], abs=1e-9)

    def test_wuji_blocks_pinch_within_limits_and_fast_closure(self):
        lim = _wuji_hand_limits("left")
        closed = np.asarray(blocks_wuji.WUJI_BLOCKS.closed, dtype=float)
        opened = np.asarray(blocks_wuji.WUJI_BLOCKS.open, dtype=float)
        assert closed.shape == (20,)
        assert opened.shape == (20,)
        assert np.all(closed >= lim[:, 0] + 0.05) and np.all(closed <= lim[:, 1] - 0.05)
        assert np.all(opened >= lim[:, 0] + 0.05) and np.all(opened <= lim[:, 1] - 0.05)
        # Max joint delta <= 0.5 rad so HandLimiter completes full stroke in <= 4 steps
        assert float(np.abs(opened - closed).max()) <= 0.5

    def test_wuji_pinch_robot_hand_joints_uses_wuji_blocks(self):
        lim = _wuji_hand_limits("left")
        arm = SimpleNamespace(
            arm_key="left_arm_joint_state",
            grip_key="left_ee_joint_state",
            robot=SimpleNamespace(config_key="left", hand_limits=lambda: lim.copy()),
        )
        robot = object.__new__(blocks_wuji.WujiPinchRobot)
        robot.arms = [arm]
        q_closed = robot.hand_joints({"left_ee_joint_state": [0.0]})["left_ee_joint_state"]
        q_open = robot.hand_joints({"left_ee_joint_state": [1.0]})["left_ee_joint_state"]
        q_rest = robot.hand_joints({"left_ee_joint_state": [2.0]})["left_ee_joint_state"]
        assert q_closed == pytest.approx(list(blocks_wuji.WUJI_BLOCKS.closed))
        assert q_open == pytest.approx(list(blocks_wuji.WUJI_BLOCKS.open))
        assert q_rest == pytest.approx([0.0] * 20)

    def test_wuji_pinch_arm_ik_falls_back_to_nominal_on_local_minimum(self):
        arm = object.__new__(blocks_wuji.WujiPinchArm)
        arm.last = np.zeros(7)
        arm.nominal = np.ones(7)
        arm.lim = np.tile(np.array([[-2.0, 2.0]]), (7, 1))
        arm.q = lambda: np.zeros(7)
        arm.error = lambda point, rot_t, pull=0.0: ("err", pull)

        def fake_solve(err, seed):
            # Seed near 0 stalls at 45 mm; seed near nominal (1.0) reaches 0.5 mm
            if np.linalg.norm(seed - arm.nominal) < 0.5:
                return SimpleNamespace(x=arm.nominal.copy(), fun=np.array([0.0005, 0.0, 0.0, 0.0, 0.0, 0.0]), cost=1e-7)
            return SimpleNamespace(x=np.zeros(7), fun=np.array([0.045, 0.0, 0.0, 0.0, 0.0, 0.0]), cost=1e-3)

        arm.solve = fake_solve
        q = arm.ik(np.zeros(3), None)
        assert q == pytest.approx(arm.nominal)
        assert arm.last == pytest.approx(arm.nominal)

    @pytest.mark.parametrize(("lift_dz", "should_place"), [(0.0, False), (0.019, False), (0.02, True), (0.06, True)])
    def test_place_guarded_by_confirmed_lift(self, monkeypatch, lift_dz, should_place):
        robot = object.__new__(blocks_wuji.WujiPinchRobot)
        start_z = 0.765
        robot._pick_start_z = {"block": start_z}
        robot.object = lambda label: (
            np.array([0.1, -0.4, start_z + lift_dz]),
            None,
            np.array([0.03, 0.03, 0.03]),
            start_z + lift_dz - 0.015,
            start_z + lift_dz + 0.015,
        )
        called = []

        def fake_super_place(self, *args, **kwargs):
            called.append((args, kwargs))
            yield {"placed": True}

        monkeypatch.setattr(sd.Robot, "place", fake_super_place)
        out = list(
            robot.place(
                None,
                None,
                np.zeros(3),
                0.015,
                1.0,
                0.0,
                np.array([0.0, -0.4]),
                0.75,
                label="block",
            )
        )
        if should_place:
            assert len(called) == 1
            assert out == [{"placed": True}]
        else:
            assert called == []
            assert out == []

    @pytest.mark.parametrize("label", [None, "untracked_block"])
    def test_place_does_not_block_when_label_missing_or_untracked(self, monkeypatch, label):
        robot = object.__new__(blocks_wuji.WujiPinchRobot)
        robot._pick_start_z = {"block": 0.765}
        called = []

        def fake_super_place(self, *args, **kwargs):
            called.append((args, kwargs))
            yield {"placed": True}

        monkeypatch.setattr(sd.Robot, "place", fake_super_place)
        out = list(
            robot.place(
                None,
                None,
                np.zeros(3),
                0.015,
                1.0,
                0.0,
                np.array([0.0, -0.4]),
                0.75,
                label=label,
            )
        )
        assert len(called) == 1
        assert out == [{"placed": True}]

    def test_top_rot_pitch_60_matches_sd_top_rot(self):
        assert np.allclose(blocks_wuji._top_rot_pitch(60.0).as_matrix(), sd.TOP_ROT.as_matrix(), atol=1e-9)

    def test_pick_prefers_clean_reach_and_place_yaw_over_borderline_dex1_yaw(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        robot = object.__new__(blocks_wuji.WujiPinchRobot)
        robot.env = SimpleNamespace()
        # Cube at yaw = 28 deg on right side: cand 28 has borderline miss=0.80, cand 118 has clean miss=0.0
        rot = Rotation.from_euler("z", np.radians(28.0 - 90.0))  # local Y axis at 28 deg
        robot.object = lambda label: (
            np.array([0.179, -0.495, 0.765]),
            rot,
            np.array([0.03, 0.03, 0.03]),
            0.750,
            0.780,
        )
        robot.grip_z = lambda b, t: 0.765

        def fake_reach_error(point, rot_t):
            yaw_deg = float(np.degrees((rot_t * sd.TOP_ROT.inv()).as_euler("zyx")[0]))
            if abs(((yaw_deg - 118.0 + 180) % 360) - 180) < 5.0:
                return 0.0
            if abs(((yaw_deg - 28.0 + 180) % 360) - 180) < 5.0:
                return 0.80
            return 5.0

        arm = SimpleNamespace(arm_key="right_arm_joint_state", reach_error=fake_reach_error)
        robot.arm_for = lambda x: arm
        captured = {}

        def fake_sd_pick(self, label, lift, close, across, prefer, period, arm):
            captured["prefer"] = prefer
            if False:
                yield {}
            return ("ok",)

        monkeypatch.setattr(sd.Robot, "pick", fake_sd_pick)
        gen = robot.pick(
            "block_1",
            lift=0.06,
            across=1,
            prefer={"right_arm_joint_state": np.radians(15.0)},
            period=np.pi / 2,
        )
        list(gen)
        chosen_deg = float(np.degrees(captured["prefer"]["right_arm_joint_state"]))
        assert chosen_deg == pytest.approx(118.0, abs=1e-3)

    @pytest.mark.parametrize(("height", "expected_dz"), [(0.015, blocks_wuji.FALLBACK_PITCH_THIN_DZ), (0.030, 0.0)])
    def test_pick_falls_back_to_steeper_pitch_when_top_rot_unreachable(self, monkeypatch, height, expected_dz):
        from scipy.spatial.transform import Rotation

        robot = object.__new__(blocks_wuji.WujiPinchRobot)
        robot.env = SimpleNamespace()
        # 180-deg block with narrow axis at -11 / +169 deg; unreachable at 60 deg, reachable at 75 deg (+169 deg)
        rot = Rotation.from_euler("z", np.radians(-11.0 - 90.0))
        bottom = 0.750
        top = bottom + height
        robot.object = lambda label: (
            np.array([-0.137, -0.483, (bottom + top) / 2]),
            rot,
            np.array([0.06, 0.03, height]),
            bottom,
            top,
        )
        base_grip_z = (bottom + top) / 2
        robot.grip_z = lambda b, t: base_grip_z

        def fake_reach_error(point, rot_t):
            # For Rz(c)*Rz(90)*Ry(pitch), approach is col 0 and its z-component is -sin(pitch).
            pitch_deg = float(np.degrees(np.arcsin(np.clip(-rot_t.as_matrix()[2, 0], -1.0, 1.0))))
            yaw_deg = float(np.degrees((rot_t * sd.TOP_ROT.inv()).as_euler("zyx")[0]))
            if abs(pitch_deg - 75.0) < 1.0 and abs(((yaw_deg - 169.0 + 180) % 360) - 180) < 5.0:
                return 0.7
            return 3.5

        arm = SimpleNamespace(arm_key="left_arm_joint_state", reach_error=fake_reach_error)
        robot.arm_for = lambda x: arm
        captured = {}

        def fake_pick_with_hand(self, arm_in, label, hand, grip, ext, narrow, bot, lift, close):
            captured["grip"] = grip.copy()
            captured["hand"] = hand
            if False:
                yield {}
            return ("fb_ok",)

        monkeypatch.setattr(blocks_wuji.WujiPinchRobot, "_pick_with_hand", fake_pick_with_hand)
        list(
            robot.pick(
                "block_0",
                lift=0.06,
                across=1,
                prefer={"left_arm_joint_state": np.radians(-15.0)},
                period=np.pi,
            )
        )
        assert captured["grip"][2] == pytest.approx(base_grip_z + expected_dz, abs=1e-9)
        pitch_used = float(np.degrees(np.arcsin(np.clip(-captured["hand"].as_matrix()[2, 0], -1.0, 1.0))))
        assert pitch_used == pytest.approx(75.0, abs=1e-3)


class TestIdleArmParkAndStageBridge:
    def test_idle_arm_park_q_mirrors_and_respects_joint_margin(self):
        lim_l = np.array(
            [[-2.0, 2.0], [-0.5, 2.0], [-2.0, 2.0], [-0.5, 2.0], [-2.0, 2.0], [-1.0, 1.0], [-1.0, 1.0]],
            dtype=float,
        )
        lim_r = np.array(
            [[-2.0, 2.0], [-2.0, 0.5], [-2.0, 2.0], [-0.5, 2.0], [-2.0, 2.0], [-1.0, 1.0], [-1.0, 1.0]],
            dtype=float,
        )
        q_l = blocks_wuji.idle_arm_park_q("left", lim_l)
        q_r = blocks_wuji.idle_arm_park_q("right", lim_r)
        assert q_l.shape == (7,) and q_r.shape == (7,)
        assert q_r[0] == pytest.approx(q_l[0])
        assert q_r[1] == pytest.approx(-q_l[1])
        assert q_r[2] == pytest.approx(-q_l[2])
        assert q_r[3] == pytest.approx(q_l[3])
        assert np.all(q_l >= lim_l[:, 0] + sd.REAL_JOINT_MARGIN - 1e-12)
        assert np.all(q_l <= lim_l[:, 1] - sd.REAL_JOINT_MARGIN + 1e-12)
        assert np.all(q_r >= lim_r[:, 0] + sd.REAL_JOINT_MARGIN - 1e-12)
        assert np.all(q_r <= lim_r[:, 1] - sd.REAL_JOINT_MARGIN + 1e-12)

    def test_park_arm_smooth_and_zero_motion_violations(self):
        lim_l = _wuji_hand_limits("left")
        lim_r = _wuji_hand_limits("right")
        arm_lim = np.tile(np.array([[-2.0, 2.0]]), (7, 1))
        arm_l = SimpleNamespace(
            arm_key="left_arm_joint_state",
            grip_key="left_ee_joint_state",
            lim=arm_lim + np.array([sd.REAL_JOINT_MARGIN, -sd.REAL_JOINT_MARGIN]),
            robot=SimpleNamespace(config_key="left", hand_limits=lambda: lim_l.copy()),
        )
        arm_r = SimpleNamespace(
            arm_key="right_arm_joint_state",
            grip_key="right_ee_joint_state",
            lim=arm_lim + np.array([sd.REAL_JOINT_MARGIN, -sd.REAL_JOINT_MARGIN]),
            robot=SimpleNamespace(config_key="right", hand_limits=lambda: lim_r.copy()),
        )
        robot = object.__new__(blocks_wuji.WujiPinchRobot)
        robot.arms = [arm_l, arm_r]
        robot.hold = {arm_l.arm_key: np.zeros(7), arm_r.arm_key: np.zeros(7)}
        robot.grip = {arm_l.grip_key: [1.0], arm_r.grip_key: [1.0]}
        robot.step = 0

        limiter = blocks_wuji.HandLimiter(
            [arm_l, arm_r],
            {arm_l.arm_key: np.zeros(7), arm_r.arm_key: np.zeros(7)},
            {arm_l.arm_key: arm_lim, arm_r.arm_key: arm_lim},
            {arm_l.grip_key: lim_l, arm_r.grip_key: lim_r},
        )
        raw_seq = list(robot.park_arm(arm_r))
        assert len(raw_seq) >= 12
        assert robot.hold[arm_r.arm_key] == pytest.approx(blocks_wuji.idle_arm_park_q("right", arm_lim))
        assert robot.grip[arm_r.grip_key] == pytest.approx([2.0])

        rec = {k: [] for a in (arm_l, arm_r) for k in (a.arm_key, a.grip_key)}
        for raw in raw_seq:
            cmd = limiter(robot.hand_joints(raw))
            for k in rec:
                rec[k].append(np.asarray(cmd[k], dtype=float))
        actions = {k: np.asarray(v, dtype=float) for k, v in rec.items()}
        states = {
            arm_l.arm_key: np.vstack([np.zeros((1, 7)), actions[arm_l.arm_key][:-1]]),
            arm_r.arm_key: np.vstack([np.zeros((1, 7)), actions[arm_r.arm_key][:-1]]),
            arm_l.grip_key: np.vstack([np.zeros((1, 20)), actions[arm_l.grip_key][:-1]]),
            arm_r.grip_key: np.vstack([np.zeros((1, 20)), actions[arm_r.grip_key][:-1]]),
        }
        summary = motion.summarize(
            states,
            actions,
            fps=30.0,
            arms=[arm_l.arm_key, arm_r.arm_key],
            limits={arm_l.arm_key: arm_lim, arm_r.arm_key: arm_lim},
        )
        assert summary["violations"] == []

    def test_stage_outcomes_bridge_to_episode_stage_attribution(self):
        env = SimpleNamespace(step_lim=900)
        robot = object.__new__(blocks_wuji.WujiPinchRobot)
        robot.env = env
        robot.step = 42
        robot._stage_outcomes = []
        robot.repair_policies = {}
        robot.closed_loop_contexts = {}
        robot.stage_monitors = {}

        ep = SimpleNamespace(stage_runner=None, dexhand_stage_outcomes=[])

        def cb(summary, outcomes):
            ep.stage_runner = summary
            ep.dexhand_stage_outcomes = list(outcomes)

        env._dexhand_stage_callback = cb
        robot._record_stage("left_arm_joint_state", clp.PrimitiveOutcome(ok=True, stage="pre_shape", code="E_OK"))
        robot._record_stage("left_arm_joint_state", clp.PrimitiveOutcome(ok=True, stage="lift", code="E_OK"))

        assert len(ep.dexhand_stage_outcomes) == 2
        assert ep.stage_runner is env._dexhand_stage_summary
        attr = early_abort.build_episode_stage_attribution(ep)
        assert attr["ok"] is True
        assert attr["terminal_code"] == "E_OK"
        assert attr["stage_counts"] == {"pre_shape": 1, "lift": 1}
        assert list(attr["stages_ordered"]) == list(bpd.PINCH_STAGES)


class TestAdaptiveTableAndTowerLift:
    def test_infer_table_z_from_method_and_layout_config(self):
        env_with_method = SimpleNamespace(table_z=lambda idx: 0.81)
        assert blocks_wuji.infer_table_z(env_with_method) == pytest.approx(0.81)

        # Pattern task style (no table_z method): 30 mm cube centered at z = 0.81 + 0.015 + 0.001 = 0.826
        env_pattern = SimpleNamespace(
            scene_manager=SimpleNamespace(
                config={
                    "env0": {
                        "Rigid": {
                            "blocks": [
                                {"category": "wood_block_cube", "default_pos": [0.1, -0.4, 0.826]},
                            ]
                        }
                    }
                }
            )
        )
        assert blocks_wuji.infer_table_z(env_pattern) == pytest.approx(0.81)
        assert blocks_wuji.nominal_point(-1, 0.81)[2] == pytest.approx(0.965)
        assert blocks_wuji.nominal_point(1, 0.75)[2] == pytest.approx(0.905)

    def test_tower_dynamic_lift_increases_with_layer_height(self, monkeypatch):
        table = 0.81
        cube_h = 0.03
        # Simulate tower layers: block_0..3, with each previous block stacked on top
        heights = {
            "block_0": (table, table + cube_h),
            "block_1": (table, table + cube_h),
            "block_2": (table, table + cube_h),
            "block_3": (table, table + cube_h),
        }
        placed_top = {}

        class FakeRobot:
            def __init__(self):
                self.arms = [SimpleNamespace(arm_key="left_arm_joint_state")]
                self.home = {"left_arm_joint_state": (np.array([-0.2, -0.4, 0.9]), None)}
                self.settle = None

            def object(self, label):
                bot, top = placed_top.get(label, heights[label])
                return np.array([0.0, -0.4, (bot + top) / 2]), None, np.array([0.03, 0.03, 0.03]), bot, top

            def arm_for(self, x):
                return self.arms[0]

            def send_aside(self, arm, pt, n):
                pass

            def finish(self):
                yield {"done": True}

        recorded_lifts = []

        def fake_atomic_pick(robot, label, lift=sd.HOVER):
            recorded_lifts.append((label, lift))
            if False:
                yield {}
            return (robot.arms[0], None, None, None, 1.0, 0.0)

        def fake_place_turned(robot, grasp, target, surface, label):
            placed_top[label] = (surface, surface + cube_h)
            yield {"placed": label}

        monkeypatch.setattr(sd, "atomic_pick", fake_atomic_pick)
        monkeypatch.setattr(sd, "place_turned", fake_place_turned)

        env = SimpleNamespace(tower_labels=lambda idx: ["block_0", "block_1", "block_2", "block_3"])
        robot = FakeRobot()
        list(blocks_wuji._build_block_tower_raw(env, robot))

        expected = [sd.HOVER + i * cube_h for i in range(4)]
        assert [lift for _, lift in recorded_lifts] == pytest.approx(expected)


class TestEnvCfgAndPlugins:
    @pytest.mark.parametrize(
        ("cfg_name", "expected_ns"),
        [
            ("g1d_blocks_studio_wuji_hand2_1_with_glove", "g1d_blocks_studio"),
            ("g1d_blocks_studio_alt_wuji_hand2_1_with_glove", "g1d_blocks_studio_alt"),
        ],
    )
    def test_env_cfg_loads_and_binds_wuji_glove_and_stereo_cameras(self, cfg_name, expected_ns):
        path = ROOT / "env_cfg" / f"{cfg_name}.yml"
        assert path.exists()
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert cfg["config_name"] == expected_ns
        assert cfg["config"]["robot"] == "g1d_blocks_studio_wuji_hand2_1_with_glove"
        assert cfg["config"]["camera"] == "g1d_dexhands_camera"
        assert cfg["observation"]["vision"]["cameras"] == ["cam_head", "cam_head_right"]
        robot_cfg_path = ROOT / "env_cfg" / "robot" / f"{cfg['config']['robot']}.yml"
        assert robot_cfg_path.exists()
        robot_info = json.loads((ROOT / "env_cfg" / "robot" / "_robot_info.json").read_text(encoding="utf-8"))
        assert robot_info[cfg["config"]["robot"]] == {"arm_dim": [7, 7], "ee_dim": [20, 20]}
        rcfg = yaml.safe_load(robot_cfg_path.read_text(encoding="utf-8"))["robots"][0]
        assert rcfg["robot_name"] == "g1d_wuji_hand2_1_with_glove"
        init_j = rcfg["init_joint_pos"]
        assert -0.4 <= init_j["left_elbow_joint"] <= 0.6 and -0.4 <= init_j["right_elbow_joint"] <= 0.6
        assert init_j["left_shoulder_pitch_joint"] > 0.4 and init_j["right_shoulder_pitch_joint"] > 0.4
        assert init_j["left_shoulder_roll_joint"] == pytest.approx(-init_j["right_shoulder_roll_joint"])
        assert (ROOT / "env_cfg" / "camera" / f"{cfg['config']['camera']}.yml").exists()
        assert (ROOT / "env_cfg" / "sim" / f"{cfg['config']['sim']}.yml").exists()

    @pytest.mark.parametrize(
        ("plugin_mod", "base_mod", "expected_task"),
        [
            ("g1d_place_block_on_mark_wuji_hand2_1", "g1d_place_block_on_mark", "g1d_place_block_on_mark"),
            ("g1d_build_block_tower_wuji_hand2_1", "g1d_build_block_tower", "g1d_build_block_tower"),
            ("g1d_line_up_blocks_wuji_hand2_1", "g1d_line_up_blocks", "g1d_line_up_blocks"),
            ("g1d_build_block_pattern_wuji_hand2_1", "g1d_build_block_pattern", "g1d_build_block_pattern"),
        ],
    )
    def test_plugin_discovery_and_interface(self, plugin_mod, base_mod, expected_task):
        mod = importlib.import_module(f"scripts.datagen.plugins.{plugin_mod}")
        base = importlib.import_module(f"scripts.datagen.plugins.{base_mod}")
        assert mod.TASK == expected_task
        assert mod.ACCEPTANCE == base.ACCEPTANCE
        assert mod.STEP_LIM == base.STEP_LIM
        assert mod.HOLD == base.HOLD
        assert mod.TAIL == base.TAIL
        assert mod.audit is base.audit
        assert issubclass(mod.Episode, base.Episode)
        assert plugin_mod in dexhand_policy.OPTIMIZED_PLUGINS
        assert f"scripts.datagen.plugins.{plugin_mod}" in early_abort.DEXHAND_STAGE_PLUGINS
        d = dexhand_policy.evaluate(expected_task, plugin_mod, "g1d_blocks_studio_wuji_hand2_1_with_glove", environ={})
        assert d.ok and d.status == "optimized" and d.hand == "wuji_hand2_1" and not d.warnings
        d_base = dexhand_policy.evaluate(
            expected_task,
            plugin_mod,
            "g1d_blocks_studio_wuji_hand2_1_with_glove",
            environ={"OFW_EXPERT_MODE": "baseline"},
        )
        assert not d_base.ok and "baseline" in d_base.error

    def test_tower_plugin_registered_in_early_abort(self):
        assert "scripts.datagen.plugins.g1d_build_block_tower_wuji_hand2_1" in early_abort.BLOCK_INTERMEDIATE


class TestHoverIkErrorPlaceAndRecoveredStage:
    def test_place_references_live_grasp_point_to_prevent_hover_ik_overshoot(self):
        from scipy.spatial.transform import Rotation

        robot = object.__new__(blocks_wuji.WujiPinchRobot)
        robot.expert_mode = "optimized"
        robot.env = SimpleNamespace(step_lim=500)
        robot._pick_start_z = {"block_1": 0.765}
        robot._block_period = {"block_1": np.pi / 2.0}
        robot._stage_outcomes = []
        robot.stage_attribution_records = []
        robot.repair_policies = {}
        robot.stage_monitors = {}
        robot.step = 100

        ctx = SimpleNamespace(
            held=True,
            consume_steps=lambda n: True,
            last_outcomes={},
            record=lambda o: ctx.last_outcomes.__setitem__(o.stage, o),
        )
        robot.closed_loop_contexts = {"right_arm_joint_state": ctx}

        # Planned place xy = [0.0, -0.42], zero in-hand slip, but hover IK stalls 29 mm in +X.
        arm_gp = [np.array([0.029, -0.42, 0.859])]
        block_pos = [np.array([0.029, -0.42, 0.859])]
        moved_keys = []

        def fake_move(arm, keys):
            moved_keys.extend(keys)
            # On descent, arm can reach the commanded XY accurately.
            if len(keys) == 3:
                pt = np.asarray(keys[0][0], dtype=float)
                arm_gp[0] = pt.copy()
                block_pos[0] = pt.copy()
            yield {"moved": True}

        robot.move = fake_move
        robot.object = lambda label: (
            block_pos[0].copy(),
            Rotation.identity(),
            np.array([0.03, 0.03, 0.03]),
            block_pos[0][2] - 0.015,
            block_pos[0][2] + 0.015,
        )
        arm = SimpleNamespace(
            arm_key="right_arm_joint_state",
            robot=SimpleNamespace(asset_name="g1d_wuji_hand2_1_with_glove"),
            grasp_point=lambda: arm_gp[0].copy(),
            reach_error=lambda pt, rot: 0.0,
        )

        list(
            robot.place(
                arm,
                Rotation.identity(),
                np.zeros(3),
                0.015,
                1.0,
                0.0,
                np.array([0.0, -0.42]),
                0.75,
                label="block_1",
            )
        )
        # Descent target (second move call, first key) must be [0.0, -0.42], NOT [-0.029, -0.42]!
        desc_target = np.asarray(moved_keys[1][0], dtype=float)
        assert desc_target[:2] == pytest.approx([0.0, -0.42], abs=1e-9)
        assert robot.env._dexhand_stage_summary.ok is True
        assert robot.env._dexhand_stage_summary.terminal_code == "E_OK"

    def test_recovered_transient_close_contact_does_not_poison_summary(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        robot = object.__new__(blocks_wuji.WujiPinchRobot)
        robot.expert_mode = "optimized"
        robot.env = SimpleNamespace(step_lim=500)
        robot._stage_outcomes = []
        robot.stage_monitors = {}
        robot.repair_policies = {}
        robot.step = 50

        ctx = SimpleNamespace(
            held=True,
            consume_steps=lambda n: True,
            last_outcomes={},
            record=lambda o: ctx.last_outcomes.__setitem__(o.stage, o),
        )
        robot.closed_loop_contexts = {"left_arm_joint_state": ctx}

        # Seed a transient close_contact failure.
        fail_close = clp.PrimitiveOutcome(ok=False, stage="close_contact", code="E_LOW_OPPOSITION", detail="transient")
        robot._record_stage("left_arm_joint_state", fail_close)
        assert robot.env._dexhand_stage_summary.ok is False

        # Mock post-pick re-evaluation returning ok=True + successful lift.
        arm = SimpleNamespace(
            arm_key="left_arm_joint_state",
            pose=lambda: (np.zeros(3), Rotation.identity()),
        )
        robot.object = lambda label: (np.array([0.0, -0.4, 0.83]), Rotation.identity(), np.ones(3) * 0.03, 0.815, 0.845)
        robot._scalar_to_joints = lambda a, g: np.zeros(20)
        robot._live_snapshot = lambda a, c, q: (SimpleNamespace(), np.zeros(20))
        ok_close = clp.PrimitiveOutcome(ok=True, stage="close_contact", code="E_OK", detail="recovered")
        ok_vh = clp.PrimitiveOutcome(ok=True, stage="verify_hold", code="E_OK", detail="ok")
        ok_lift = clp.PrimitiveOutcome(ok=True, stage="lift", code="E_OK", detail="ok")
        monkeypatch.setattr(clp, "evaluate_holding", lambda *a, **kw: ok_close)
        monkeypatch.setattr(clp, "verify_hold", lambda *a, **kw: ok_vh)
        monkeypatch.setattr(clp, "lift", lambda *a, **kw: ok_lift)

        robot._record_post_pick_stages("block_0", arm, 0.0, 0.765)
        assert robot.env._dexhand_stage_summary.ok is True
        assert robot.env._dexhand_stage_summary.first_failed_stage is None
        assert robot.env._dexhand_stage_summary.terminal_code == "E_OK"
        assert all(o.ok for o in robot._stage_outcomes)


class TestArmPostureNaturalness:
    def test_posture_cost_is_mirror_symmetric_and_penalizes_twisted_poses(self):
        q_nat_l = blocks_wuji.NATURAL_POSTURE_Q_LEFT.copy()
        q_nat_r = q_nat_l * blocks_wuji._RIGHT_ARM_MIRROR_SIGN
        assert blocks_wuji.arm_posture_cost(q_nat_l, "left") == pytest.approx(0.0, abs=1e-12)
        assert blocks_wuji.arm_posture_cost(q_nat_r, "right") == pytest.approx(0.0, abs=1e-12)

        # Twisted tower L2 branch: sh_yaw=+105 deg, elbow=+117 deg, wr_roll=-91 deg, wr_pitch=-90 deg
        q_twisted_l = np.radians([-49.6, 52.8, 104.9, 117.1, -91.5, -89.6, 89.6])
        q_twisted_r = q_twisted_l * blocks_wuji._RIGHT_ARM_MIRROR_SIGN
        c_l = blocks_wuji.arm_posture_cost(q_twisted_l, "left")
        c_r = blocks_wuji.arm_posture_cost(q_twisted_r, "right")
        assert c_l == pytest.approx(c_r, rel=1e-9)
        assert c_l > 20.0
        # Comfortable working pose stays well below twist trigger
        q_good_l = np.radians([12.5, 34.2, -13.9, -10.4, 49.0, 3.4, -17.6])
        assert blocks_wuji.arm_posture_cost(q_good_l, "left") < blocks_wuji.POSTURE_TWIST_TRIGGER

    def test_wuji_pinch_arm_ik_escapes_twisted_branch_to_natural_solution(self):
        arm = object.__new__(blocks_wuji.WujiPinchArm)
        arm._side = "left"
        arm.arm_key = "left_arm_joint_state"
        arm.lim = np.tile(np.array([[-2.5, 2.5]]), (7, 1))
        arm.natural_q = blocks_wuji.NATURAL_POSTURE_Q_LEFT.copy()
        arm.nominal = blocks_wuji.NATURAL_POSTURE_Q_LEFT.copy()
        q_twisted = np.radians([-45.0, 40.0, 100.0, 115.0, -95.0, -85.0, 80.0])
        arm.last = q_twisted.copy()
        arm.q = lambda: q_twisted.copy()
        arm.error = lambda point, rot_t, pull=0.0, reg_weights=None: ("err", pull, reg_weights is not None)

        def fake_solve(err, seed):
            if np.linalg.norm(seed - arm.natural_q) < 0.8:
                return SimpleNamespace(x=arm.natural_q.copy(), fun=np.zeros(6), cost=0.0)
            return SimpleNamespace(x=q_twisted.copy(), fun=np.zeros(6), cost=0.0)

        arm.solve = fake_solve
        sol = arm.ik(np.zeros(3), None)
        assert sol == pytest.approx(arm.natural_q)

    def test_pick_prefers_natural_posture_yaw_over_twisted_symmetric_yaw(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        robot = object.__new__(blocks_wuji.WujiPinchRobot)
        robot.expert_mode = "optimized"
        robot.env = SimpleNamespace(pattern=None)
        robot.closed_loop_contexts = {}
        robot.collision_managers = {}
        robot._stage_outcomes = []
        robot.object = lambda label: (
            np.array([-0.15, -0.42, 0.765]),
            Rotation.identity(),
            np.array([0.03, 0.06, 0.03]),
            0.75,
            0.78,
        )

        # Two 180-deg symmetric candidates: yaw = +90 deg (twisted) vs -90 deg (natural), both miss=0.1.
        # Even if prefer wants +90 deg, much lower posture_cost at -90 deg must win.
        def fake_eval_pose(point, rot_t):
            yaw_deg = float(np.degrees((rot_t * sd.TOP_ROT.inv()).as_euler("zyx")[0]))
            if abs(yaw_deg - 90.0) < 20.0:
                return 0.1, 12.0, np.zeros(7)
            return 0.1, 0.2, np.zeros(7)

        arm = SimpleNamespace(
            arm_key="left_arm_joint_state",
            robot=None,
            evaluate_pose=fake_eval_pose,
            reach_error=lambda p, r: 0.1,
        )
        robot.arms = [arm]
        robot.arm_for = lambda x: arm

        chosen_prefer = {}

        def fake_sd_pick(self_arg, label, lift, close, across, prefer, period, arm_arg):
            chosen_prefer.update(prefer)
            if False:
                yield {}
            return (arm_arg, Rotation.identity(), np.zeros(3), 0.015, 1.0, 0.0)

        monkeypatch.setattr(sd.Robot, "pick", fake_sd_pick)
        monkeypatch.setattr(sd, "PATTERN_PLACE_YAW", {"left_arm_joint_state": np.radians(90.0)})
        list(robot.pick("block_0", across=1, prefer={"left_arm_joint_state": np.radians(90.0)}, period=np.pi))
        assert np.degrees(chosen_prefer["left_arm_joint_state"]) == pytest.approx(-90.0, abs=1.0)

    def test_pick_tier2_fallback_does_not_choose_worse_miss_and_posture(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        robot = object.__new__(blocks_wuji.WujiPinchRobot)
        robot.expert_mode = "optimized"
        robot.env = SimpleNamespace(pattern=None)
        robot.closed_loop_contexts = {}
        robot.collision_managers = {}
        robot._stage_outcomes = []
        robot.object = lambda label: (
            np.array([-0.114, -0.389, 0.782]),
            Rotation.identity(),
            np.array([0.031, 0.031, 0.016]),
            0.774,
            0.790,
        )

        # Reproduce tower L2 tier-2 case: 60 deg has miss=3.23, pcost=5.22; steeper fallback
        # pitches (72..78 deg) have WORSE miss=4.35 and WORSE pcost=8.54.
        # Fallback must NOT replace 60 deg when both miss and posture worsen.
        def fake_eval_pose(point, rot_t):
            # Extract tilt relative to 60-deg TOP_ROT: exact 60 deg has z-axis dot closer to TOP_ROT.
            z60 = sd.TOP_ROT.apply([0.0, 0.0, 1.0])[2]
            z_cur = rot_t.apply([0.0, 0.0, 1.0])[2]
            if abs(z_cur - z60) < 0.02:
                return 3.23, 5.22, np.zeros(7)
            return 4.35, 8.54, np.zeros(7)

        arm = SimpleNamespace(
            arm_key="left_arm_joint_state",
            robot=None,
            evaluate_pose=fake_eval_pose,
            reach_error=lambda p, r: 3.23,
        )
        robot.arms = [arm]
        robot.arm_for = lambda x: arm

        used_fallback = {"called": False}

        def fake_pick_with_hand(*a, **kw):
            used_fallback["called"] = True
            if False:
                yield {}
            return (arm, Rotation.identity(), np.zeros(3), 0.015, 1.0, 0.0)

        def fake_sd_pick(self_arg, label, lift, close, across, prefer, period, arm_arg):
            if False:
                yield {}
            return (arm_arg, Rotation.identity(), np.zeros(3), 0.015, 1.0, 0.0)

        monkeypatch.setattr(robot, "_pick_with_hand", fake_pick_with_hand)
        monkeypatch.setattr(sd.Robot, "pick", fake_sd_pick)
        monkeypatch.setattr(sd, "PATTERN_PLACE_YAW", {"left_arm_joint_state": np.radians(-90.0)})
        list(robot.pick("block_2", across=1, prefer={"left_arm_joint_state": np.radians(-90.0)}, period=np.pi))
        assert used_fallback["called"] is False

    def test_torso_clearance_shoulder_roll_outward_and_yaw_in_bounds(self, monkeypatch):
        """Exercise WujiPinchArm.__init__ directly for both arms to verify outward roll & inward yaw bounds."""
        assert blocks_wuji.SHOULDER_ROLL_OUTWARD_MIN == pytest.approx(0.14)
        assert blocks_wuji.WUJI_BLOCKS.shoulder_yaw_in == pytest.approx(0.75)

        joint_names_for = {
            "left": [
                "left_shoulder_pitch_joint",
                "left_shoulder_roll_joint",
                "left_shoulder_yaw_joint",
                "left_elbow_joint",
                "left_wrist_roll_joint",
                "left_wrist_pitch_joint",
                "left_wrist_yaw_joint",
            ],
            "right": [
                "right_shoulder_pitch_joint",
                "right_shoulder_roll_joint",
                "right_shoulder_yaw_joint",
                "right_elbow_joint",
                "right_wrist_roll_joint",
                "right_wrist_pitch_joint",
                "right_wrist_yaw_joint",
            ],
        }
        soft_limits = np.array(
            [
                [-2.5, 2.5],
                [-1.5, 1.5],  # shoulder_roll
                [-2.5, 2.5],  # shoulder_yaw
                [-1.5, 1.5],
                [-1.5, 1.5],
                [-1.5, 1.5],
                [-1.5, 1.5],
            ],
            dtype=float,
        )

        def fake_super_init(self_arm, env, robot, geo, pinch=None):
            self_arm.env = env
            self_arm.robot = robot
            self_arm.geo = geo
            self_arm.pinch = pinch or blocks_wuji.WUJI_BLOCKS
            self_arm.arm_key = f"{robot.config_key}_arm_joint_state"
            self_arm.cols = list(range(7))
            self_arm.key = SimpleNamespace(
                joint_names=joint_names_for[robot.config_key],
                data=SimpleNamespace(soft_joint_pos_limits=soft_limits[None, :, :]),
            )

        monkeypatch.setattr(blocks_wuji.bpd.PinchArm, "__init__", fake_super_init)
        monkeypatch.setattr(blocks_wuji.WujiPinchArm, "q", lambda self_arm: np.zeros(7))
        monkeypatch.setattr(blocks_wuji.WujiPinchArm, "error", lambda self_arm, *a, **kw: lambda q: np.zeros(6))
        monkeypatch.setattr(
            blocks_wuji.WujiPinchArm,
            "solve",
            lambda self_arm, err, seed: SimpleNamespace(x=np.asarray(seed, dtype=float), fun=np.zeros(6), cost=0.0),
        )
        monkeypatch.setattr(
            sd,
            "PATTERN_PLACE_YAW",
            {"left_arm_joint_state": np.radians(-90.0), "right_arm_joint_state": np.radians(90.0)},
        )

        left_arm = blocks_wuji.WujiPinchArm(
            SimpleNamespace(), SimpleNamespace(config_key="left"), SimpleNamespace(), table_z=0.75
        )
        assert left_arm.lim[1, 0] == pytest.approx(0.14)  # left shoulder_roll lower bound strictly outward (+8.0 deg)
        assert left_arm.lim[2, 0] == pytest.approx(-0.75)  # left shoulder_yaw inward bound
        assert left_arm.natural_q[1] >= 0.14 - 1e-9

        right_arm = blocks_wuji.WujiPinchArm(
            SimpleNamespace(), SimpleNamespace(config_key="right"), SimpleNamespace(), table_z=0.75
        )
        assert right_arm.lim[1, 1] == pytest.approx(-0.14)  # right shoulder_roll upper bound outward (-8.0 deg)
        assert right_arm.lim[2, 1] == pytest.approx(0.75)  # right shoulder_yaw inward bound
        assert right_arm.natural_q[1] <= -0.14 + 1e-9

    def test_pick_shallower_fallback_pitch_rescues_thick_block_and_skips_thin_block(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        # 1. On a standard 30 mm cube, shallower pitch (44 deg) rescues an unreachable 60 deg pose.
        robot = object.__new__(blocks_wuji.WujiPinchRobot)
        robot.expert_mode = "optimized"
        robot.env = SimpleNamespace(pattern=None)
        robot.closed_loop_contexts = {}
        robot.collision_managers = {}
        robot._stage_outcomes = []
        robot.object = lambda label: (
            np.array([-0.161, -0.494, 0.765]),
            Rotation.identity(),
            np.array([0.058, 0.029, 0.029]),  # standard 29 mm block (> THIN_BLOCK_HEIGHT)
            0.750,
            0.779,
        )

        z44 = blocks_wuji._top_rot_pitch(44.0).apply([0.0, 0.0, 1.0])[2]
        z72 = blocks_wuji._top_rot_pitch(72.0).apply([0.0, 0.0, 1.0])[2]

        def fake_eval_pose(point, rot_t):
            z_cur = rot_t.apply([0.0, 0.0, 1.0])[2]
            if abs(z_cur - z44) < 0.02:
                return 0.30, 0.45, np.zeros(7)
            return 2.50, 5.0, np.zeros(7)

        arm = SimpleNamespace(
            arm_key="left_arm_joint_state",
            robot=None,
            evaluate_pose=fake_eval_pose,
            reach_error=lambda p, r: 2.50,
        )
        robot.arms = [arm]
        robot.arm_for = lambda x: arm

        captured = {}

        def fake_pick_with_hand(arm_a, label, hand, grip, ext, narrow, bottom, lift, close):
            captured["grip"] = grip.copy()
            captured["hand"] = hand
            if False:
                yield {}
            return (arm_a, hand, np.zeros(3), 0.015, 1.0, 0.0)

        monkeypatch.setattr(robot, "_pick_with_hand", fake_pick_with_hand)
        monkeypatch.setattr(sd, "PATTERN_PLACE_YAW", {"left_arm_joint_state": np.radians(-90.0)})
        expected_grip_z = robot.grip_z(0.750, 0.779)
        list(robot.pick("block_1", across=1, prefer={"left_arm_joint_state": np.radians(-90.0)}, period=np.pi))
        assert "grip" in captured
        assert captured["grip"][2] == pytest.approx(expected_grip_z, abs=1e-6)
        assert abs(captured["hand"].apply([0.0, 0.0, 1.0])[2] - z44) < 0.02

        # 2. On a thin 15 mm tile (<= THIN_BLOCK_HEIGHT), shallower pitches (< 60 deg) must be skipped
        #    so curled ring/pinky fingers do not collide with the tabletop.
        captured.clear()
        robot.object = lambda label: (
            np.array([-0.149, -0.489, 0.757]),
            Rotation.identity(),
            np.array([0.030, 0.030, 0.015]),  # thin 15 mm tile
            0.750,
            0.765,
        )

        def fake_sd_pick(self_arg, label, lift, close, across, prefer, period, arm_arg):
            if False:
                yield {}
            return (arm_arg, Rotation.identity(), np.zeros(3), 0.008, 1.0, 0.0)

        monkeypatch.setattr(sd.Robot, "pick", fake_sd_pick)
        list(robot.pick("block_2", across=1, prefer={"left_arm_joint_state": np.radians(-90.0)}, period=np.pi))
        assert "grip" not in captured

        # 3. On a thin 15 mm tile, a steeper fallback pitch (> 60 deg, e.g. 72 deg) IS still allowed
        #    and applies +FALLBACK_PITCH_THIN_DZ extra tabletop clearance to grip_z.
        def fake_eval_pose_steep(point, rot_t):
            z_cur = rot_t.apply([0.0, 0.0, 1.0])[2]
            if abs(z_cur - z72) < 0.02:
                return 0.25, 0.60, np.zeros(7)
            return 2.50, 5.0, np.zeros(7)

        arm.evaluate_pose = fake_eval_pose_steep
        expected_thin_grip_z = robot.grip_z(0.750, 0.765) + blocks_wuji.FALLBACK_PITCH_THIN_DZ
        list(robot.pick("block_2", across=1, prefer={"left_arm_joint_state": np.radians(-90.0)}, period=np.pi))
        assert "grip" in captured
        assert captured["grip"][2] == pytest.approx(expected_thin_grip_z, abs=1e-6)
        assert abs(captured["hand"].apply([0.0, 0.0, 1.0])[2] - z72) < 0.02


class TestPhase1BlockPlugins:
    PHASE1_TASKS = (
        ("g1d_pick_named_block", "pick_named_block_actions"),
        ("g1d_stack_block_on_block", "stack_block_on_block_actions"),
        ("g1d_rotate_block_parallel", "rotate_block_parallel_actions"),
        ("g1d_put_block_in_tray", "put_block_in_tray_actions"),
        ("g1d_sort_blocks_by_color", "sort_blocks_by_color_actions"),
        ("g1d_sort_blocks_by_shape", "sort_blocks_by_shape_actions"),
    )

    @pytest.mark.parametrize(("task", "fn_name"), PHASE1_TASKS)
    def test_phase1_plugin_registered_and_policy_compliant(self, task, fn_name):
        plugin_name = f"{task}_wuji_hand2_1"
        assert plugin_name in dexhand_policy.OPTIMIZED_PLUGINS
        assert f"scripts.datagen.plugins.{plugin_name}" in early_abort.DEXHAND_STAGE_PLUGINS
        assert task in blocks_wuji.DEMOS
        assert blocks_wuji.DEMOS[task] is getattr(blocks_wuji, fn_name)

        for hand in ("wuji_hand2_1", "wuji_hand2_2"):
            d = dexhand_policy.evaluate(
                task, plugin_name, "g1d_blocks_studio_wuji_hand2_1_with_glove", hand=hand, environ={}
            )
            assert d.ok and d.status == "optimized" and not d.warnings
        d_base = dexhand_policy.evaluate(
            task,
            plugin_name,
            "g1d_blocks_studio_wuji_hand2_1_with_glove",
            hand="wuji_hand2_1",
            environ={"OFW_EXPERT_MODE": "baseline"},
        )
        assert not d_base.ok

        base_mod = importlib.import_module(f"scripts.datagen.plugins.{task}")
        wuji_mod = importlib.import_module(f"scripts.datagen.plugins.{plugin_name}")
        for attr in ("TASK", "ACCEPTANCE", "STEP_LIM", "TAIL", "HOLD", "audit"):
            assert getattr(wuji_mod, attr) == getattr(base_mod, attr)

    def _make_stub_robot(self, objects: dict[str, tuple]):
        from scipy.spatial.transform import Rotation

        left_arm = SimpleNamespace(
            arm_key="left_arm_joint_state",
            grip_key="left_ee_joint_state",
            pose=lambda: (np.array([-0.15, -0.40, 0.85]), sd.TOP_ROT),
            grasp_point=lambda: np.array([-0.15, -0.40, 0.85]),
        )
        right_arm = SimpleNamespace(
            arm_key="right_arm_joint_state",
            grip_key="right_ee_joint_state",
            pose=lambda: (np.array([0.15, -0.40, 0.85]), sd.TOP_ROT),
            grasp_point=lambda: np.array([0.15, -0.40, 0.85]),
        )
        robot = SimpleNamespace(
            env=SimpleNamespace(),
            arms=[left_arm, right_arm],
            home={
                left_arm.arm_key: (np.array([-0.20, -0.40, 0.85]), Rotation.identity()),
                right_arm.arm_key: (np.array([0.20, -0.40, 0.85]), Rotation.identity()),
            },
            arm_for=lambda x: left_arm if x < 0 else right_arm,
            object=lambda label: objects[label],
            settle=None,
            parked=[],
            moves=[],
            placed=[],
            asides=[],
            finished=False,
        )

        def park_arm(arm):
            robot.parked.append(arm.arm_key)
            yield {"park": arm.arm_key}

        def move(arm, keys):
            robot.moves.append((arm.arm_key, keys))
            yield {"move": arm.arm_key, "grip": keys[-1][2]}

        def place(
            arm,
            hand,
            offset,
            grip_height,
            open_cmd,
            close_cmd,
            xy,
            surface,
            carry=48,
            label=None,
            hover=sd.HOVER,
            *,
            check_yaw=True,
            xy_tol_m=0.015,
        ):
            robot.placed.append(
                dict(
                    arm=arm.arm_key,
                    hand=hand,
                    open_cmd=open_cmd,
                    close_cmd=close_cmd,
                    xy=np.asarray(xy, dtype=float),
                    surface=float(surface),
                    carry=carry,
                    label=label,
                    hover=float(hover),
                    check_yaw=check_yaw,
                    xy_tol_m=float(xy_tol_m),
                )
            )
            yield {"place": label}

        def send_aside(arm, pt, steps):
            robot.asides.append((arm.arm_key, np.asarray(pt, dtype=float), steps))

        def finish():
            robot.finished = True
            yield {"finish": True}

        robot.park_arm = park_arm
        robot.move = move
        robot.place = place
        robot.send_aside = send_aside
        robot.finish = finish
        return robot, left_arm, right_arm

    def test_pick_named_block_holds_hover_and_never_calls_finish_or_release(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        objects = {
            "target_block": (
                np.array([-0.15, -0.42, 0.765]),
                Rotation.identity(),
                np.array([0.03, 0.03, 0.03]),
                0.75,
                0.78,
            ),
        }
        robot, left_arm, _ = self._make_stub_robot(objects)
        picked = {}

        def fake_atomic_pick(r, label, lift=sd.HOVER):
            picked["label"] = label
            picked["lift"] = lift
            yield {"pick": label}
            return (left_arm, sd.TOP_ROT, np.zeros(3), 0.015, 1.0, 0.25)

        monkeypatch.setattr(sd, "atomic_pick", fake_atomic_pick)
        steps = list(blocks_wuji._pick_named_block_raw(robot.env, robot))
        assert robot.parked == ["right_arm_joint_state"]
        assert picked == {"label": "target_block", "lift": sd.PICK_LIFT}
        assert robot.finished is False
        assert len(robot.moves) == 1
        assert robot.moves[0][1][-1][2] == pytest.approx(0.25)  # still holding closed
        assert robot.moves[0][1][-1][3] == sd.PICK_HOLD
        assert steps[-1]["grip"] == pytest.approx(0.25)

    def test_stack_block_on_block_dynamic_lift_and_place_turned(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        objects = {
            "top_block": (
                np.array([-0.16, -0.44, 0.765]),
                Rotation.identity(),
                np.array([0.03, 0.03, 0.03]),
                0.75,
                0.78,
            ),
            "base_block": (
                np.array([-0.14, -0.40, 0.765]),
                Rotation.identity(),
                np.array([0.03, 0.03, 0.03]),
                0.75,
                0.78,
            ),
        }
        robot, left_arm, _ = self._make_stub_robot(objects)
        calls = {}

        def fake_atomic_pick(r, label, lift=sd.HOVER):
            calls["lift"] = lift
            yield {"pick": label}
            return (left_arm, sd.TOP_ROT, np.zeros(3), 0.015, 1.0, 0.2)

        def fake_place_turned(r, grasp, xy, surface, label):
            calls["place"] = (np.asarray(xy, dtype=float), float(surface), label)
            yield {"place_turned": label}

        monkeypatch.setattr(sd, "atomic_pick", fake_atomic_pick)
        monkeypatch.setattr(sd, "place_turned", fake_place_turned)
        list(blocks_wuji._stack_block_on_block_raw(robot.env, robot))
        assert robot.parked == ["right_arm_joint_state"]
        assert calls["lift"] == pytest.approx(sd.HOVER + 0.03)
        assert calls["place"][0] == pytest.approx([-0.14, -0.40])
        assert calls["place"][1] == pytest.approx(0.78)
        assert calls["place"][2] == "top_block"
        assert robot.finished is True

    def test_rotate_block_parallel_parks_idle_and_aligns_at_start_xy(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        objects = {
            "block": (np.array([0.16, -0.43, 0.758]), Rotation.identity(), np.array([0.06, 0.03, 0.015]), 0.75, 0.765),
        }
        robot, _, right_arm = self._make_stub_robot(objects)
        calls = {}

        def fake_atomic_pick(r, label, lift=sd.HOVER):
            calls["pick"] = label
            yield {"pick": label}
            return (right_arm, sd.TOP_ROT, np.zeros(3), 0.008, 1.0, 0.2)

        def fake_place_turned(r, grasp, xy, surface, label):
            calls["place"] = (np.asarray(xy, dtype=float), float(surface), label)
            yield {"place_turned": label}

        monkeypatch.setattr(sd, "atomic_pick", fake_atomic_pick)
        monkeypatch.setattr(sd, "place_turned", fake_place_turned)
        list(blocks_wuji._rotate_block_parallel_raw(robot.env, robot))
        assert robot.parked == ["left_arm_joint_state"]
        assert calls["pick"] == "block"
        assert calls["place"][0] == pytest.approx([0.16, -0.43])
        assert calls["place"][1] == pytest.approx(0.75)
        assert robot.finished is True

    def test_put_block_in_tray_clears_rim_and_uses_tray_hover(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        objects = {
            "target_block": (
                np.array([-0.15, -0.42, 0.758]),
                Rotation.identity(),
                np.array([0.03, 0.03, 0.015]),
                0.75,
                0.765,
            ),
            "tray": (np.array([0.0, -0.42, 0.7625]), Rotation.identity(), np.array([0.07, 0.13, 0.025]), 0.75, 0.775),
        }
        robot, left_arm, _ = self._make_stub_robot(objects)
        calls = {}

        def fake_atomic_pick(r, label, lift=sd.HOVER):
            calls["lift"] = lift
            yield {"pick": label}
            return (left_arm, sd.TOP_ROT, np.zeros(3), 0.008, 1.0, 0.2)

        monkeypatch.setattr(sd, "atomic_pick", fake_atomic_pick)
        monkeypatch.setattr(sd, "layout_entry", lambda env, label: {"category": "wood_block_tile"})
        monkeypatch.setattr(
            sd,
            "PATTERN_PLACE_YAW",
            {"left_arm_joint_state": np.radians(-90.0), "right_arm_joint_state": np.radians(90.0)},
        )
        list(blocks_wuji._put_block_in_tray_raw(robot.env, robot))
        assert robot.parked == ["right_arm_joint_state"]
        assert calls["lift"] == pytest.approx(sd.HOVER + 0.025)
        assert len(robot.placed) == 1
        p = robot.placed[0]
        assert p["xy"] == pytest.approx([0.0, -0.42])
        assert p["surface"] == pytest.approx(0.775 + blocks_wuji.TRAY_DROP_CLEAR)
        assert p["hover"] == pytest.approx(blocks_wuji.TRAY_HOVER)
        assert p["open_cmd"] == pytest.approx(sd.TURNED_RELEASE)
        assert p["check_yaw"] is False
        assert p["xy_tol_m"] == pytest.approx(blocks_wuji.TRAY_PLACE_XY_TOL)
        assert robot.finished is True

    def test_sort_blocks_uses_rim_clearance_slot_order_and_left_then_right(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        objects = {
            "box_0": (
                np.array([-0.045, -0.42, 0.7625]),
                Rotation.identity(),
                np.array([0.07, 0.13, 0.025]),
                0.75,
                0.775,
            ),
            "box_1": (
                np.array([0.045, -0.42, 0.7625]),
                Rotation.identity(),
                np.array([0.07, 0.13, 0.025]),
                0.75,
                0.775,
            ),
            "b0": (np.array([-0.15, -0.42, 0.765]), Rotation.identity(), np.array([0.03, 0.03, 0.03]), 0.75, 0.78),
            "b1": (np.array([-0.16, -0.48, 0.765]), Rotation.identity(), np.array([0.03, 0.03, 0.03]), 0.75, 0.78),
            "b2": (np.array([0.15, -0.42, 0.765]), Rotation.identity(), np.array([0.03, 0.03, 0.03]), 0.75, 0.78),
            "b3": (np.array([0.16, -0.48, 0.765]), Rotation.identity(), np.array([0.03, 0.03, 0.03]), 0.75, 0.78),
        }
        robot, left_arm, right_arm = self._make_stub_robot(objects)
        robot.env = SimpleNamespace(
            BOXES=("box_0", "box_1"),
            groups=[{"box_0": ["b0", "b2"], "box_1": ["b1", "b3"]}],
        )
        pick_lifts = []

        def fake_pick(label, lift=sd.LIFT, across=None, prefer=None, period=np.pi, arm=None):
            pick_lifts.append((label, arm.arm_key, lift))
            yield {"pick": label}
            return (arm, sd.TOP_ROT, np.zeros(3), 0.015, 1.0, 0.2)

        robot.pick = fake_pick
        monkeypatch.setattr(sd, "layout_entry", lambda env, label: {"category": "wood_block_cube"})
        monkeypatch.setattr(
            sd,
            "PATTERN_PLACE_YAW",
            {"left_arm_joint_state": np.radians(-90.0), "right_arm_joint_state": np.radians(90.0)},
        )
        list(blocks_wuji._sort_blocks_raw(robot.env, robot))
        assert robot.parked == []  # both arms used
        assert [arm_k for _, arm_k, _ in pick_lifts] == [
            "left_arm_joint_state",
            "left_arm_joint_state",
            "right_arm_joint_state",
            "right_arm_joint_state",
        ]
        assert all(lift == pytest.approx(sd.HOVER + 0.025) for _, _, lift in pick_lifts)
        assert len(robot.placed) == 4
        for p in robot.placed:
            assert p["surface"] == pytest.approx(0.775 + blocks_wuji.TRAY_DROP_CLEAR)
            assert p["hover"] == pytest.approx(blocks_wuji.TRAY_HOVER)
            assert p["open_cmd"] == pytest.approx(sd.TURNED_RELEASE)
            assert p["check_yaw"] is False
            assert p["xy_tol_m"] == pytest.approx(blocks_wuji.TRAY_PLACE_XY_TOL)
        # Smart cross-midline slot assignment: same-side b0 (left -> box_0) takes near slot 1 (-0.45),
        # saving far slot 0 (-0.39) for cross-midline b2 (right -> box_0).
        box0_drops = {p["label"]: p["xy"][1] for p in robot.placed if p["label"] in ("b0", "b2")}
        assert box0_drops["b0"] == pytest.approx(-0.45)
        assert box0_drops["b2"] == pytest.approx(-0.39)
        box1_drops = {p["label"]: p["xy"][1] for p in robot.placed if p["label"] in ("b1", "b3")}
        assert box1_drops["b1"] == pytest.approx(-0.39)
        assert box1_drops["b3"] == pytest.approx(-0.45)
        assert len(robot.asides) == 2
        assert robot.finished is True

    @pytest.mark.parametrize(("task", "fn_name"), PHASE1_TASKS)
    def test_phase1_plugin_episode_wires_stage_callback_and_summary(self, task, fn_name, monkeypatch):
        plugin_mod = importlib.import_module(f"scripts.datagen.plugins.{task}_wuji_hand2_1")
        ep = object.__new__(plugin_mod.Episode)
        ep.env = SimpleNamespace(
            task_name=task,
            BY="color",
            robot_manager=SimpleNamespace(
                robot_list=[SimpleNamespace(type="target", asset_name="g1d_wuji_hand2_1_with_glove")]
            ),
        )
        ep.meta = {"task": task}
        ep.groups = {"box_0": ["b0"], "box_1": ["b1"]}
        ep.labels = ["b0", "b1"]
        ep.tray_of = [0, 1]
        ep.start = {"trays": [], "cards": []}
        ep.last = None
        ep.expert_mode = dexhand_policy.resolve_expert_mode({})
        ep.dexhand_stage_outcomes = []
        ep.stage_runner = None
        ep._gen = None

        closed = {"flag": False}
        called = {}

        def fake_gen(env, *, expert_mode=None):
            called["expert_mode"] = expert_mode
            outcome = clp.PrimitiveOutcome(ok=True, stage="lift", code="E_OK", detail="ok", steps_used=1)
            summary = SimpleNamespace(
                ok=True,
                stages_ordered=list(bpd.PINCH_STAGES),
                passes_used=1,
                retries=0,
                steps_used=10,
                step_budget=300,
                first_failed_stage=None,
                terminal_code="E_OK",
                history=[outcome],
                last_outcomes={"lift": outcome},
            )
            env._dexhand_stage_callback(summary, [outcome])
            try:
                yield {"dummy": [0.0]}
            finally:
                closed["flag"] = True

        monkeypatch.setattr(blocks_wuji, fn_name, fake_gen)
        gen = ep.actions()
        assert next(gen) == {"dummy": [0.0]}
        out = ep.summary()
        assert closed["flag"] is True
        assert called["expert_mode"] == "optimized"
        assert out["hand_name"] == "g1d_wuji_hand2_1_with_glove"
        assert out["expert_mode"] == "optimized"
        assert out["stage_attribution"]["ok"] is True
        assert out["stage_attribution"]["terminal_code"] == "E_OK"

    def test_place_in_tray_real_place_skips_yaw_comp_and_accepts_cavity_bounce(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        from scripts.dexhands import hand_registry as hr

        spec = hr.get_dexhand_spec("wuji_hand2_1")

        def _run_drop(end_xy: list[float], end_yaw_deg: float, *, mode: str = "optimized"):
            ctx = clp.ClosedLoopHandContext(rig=None, tactile_bridge=None, spec=spec, side="left", step_budget=300)
            ctx.held = True
            robot = object.__new__(blocks_wuji.WujiPinchRobot)
            robot.expert_mode = mode
            robot.closed_loop_contexts = {"left_arm_joint_state": ctx}
            robot.repair_policies = {}
            robot.stage_monitors = {}
            robot.stage_attribution_records = []
            robot._stage_outcomes = []
            robot._pick_start_z = {"target_block": 0.765}
            robot._block_period = {"target_block": np.pi / 2.0}
            robot.step = 50
            robot.env = SimpleNamespace(task_name="g1d_put_block_in_tray", step_lim=1200)

            arm = SimpleNamespace(
                arm_key="left_arm_joint_state",
                grip_key="left_ee_joint_state",
                pose=lambda: (np.array([0.0, -0.42, 0.85]), sd.TOP_ROT),
                grasp_point=lambda: np.array([0.0, -0.42, 0.85]),
                reach_error=lambda pt, rot: 0.1,
                robot=SimpleNamespace(asset_name="g1d_wuji_hand2_1_with_glove"),
            )

            calls = {"n": 0}

            def fake_object(label):
                calls["n"] += 1
                if calls["n"] <= 4:  # _place_in_tray + lift check + hover + live_pos
                    return (
                        np.array([0.0, -0.42, 0.845]),
                        Rotation.from_euler("z", end_yaw_deg, degrees=True),
                        np.array([0.03, 0.03, 0.03]),
                        0.75,
                        0.78,
                    )
                return (
                    np.array([end_xy[0], end_xy[1], 0.769]),
                    Rotation.from_euler("z", end_yaw_deg, degrees=True),
                    np.array([0.03, 0.03, 0.03]),
                    0.754,
                    0.784,
                )

            moves = []

            def fake_move(a, keys):
                moves.append(keys)
                yield {"m": len(keys)}

            robot.object = fake_object
            robot.move = fake_move
            monkeypatch.setattr(sd, "layout_entry", lambda env, label: {"category": "wood_block_cube"})
            monkeypatch.setattr(
                sd,
                "PATTERN_PLACE_YAW",
                {"left_arm_joint_state": np.radians(-90.0), "right_arm_joint_state": np.radians(90.0)},
            )
            grasp = (arm, sd.TOP_ROT, np.zeros(3), 0.015, 1.0, 0.2)
            list(blocks_wuji._place_in_tray(robot, grasp, np.array([0.0, -0.42]), 0.775, "target_block"))
            return robot, moves

        # 1. Clean cavity drop with 18 mm XY bounce and 22 deg yaw bounce: no hover yaw-comp move, E_OK
        robot_ok, moves_ok = _run_drop([0.018, -0.42], 22.0, mode="optimized")
        assert len(moves_ok) == 2  # hover + descend/release/retract (no 3rd yaw-comp move)
        assert len(robot_ok._stage_outcomes) == 1
        assert robot_ok._stage_outcomes[0].ok is True
        assert robot_ok._stage_outcomes[0].code == "E_OK"
        assert robot_ok.env._dexhand_stage_summary.ok is True

        # 2. Out-of-cavity bounce (32 mm > TRAY_PLACE_XY_TOL 25 mm): properly flagged as failure
        robot_bad, _ = _run_drop([0.032, -0.42], 5.0, mode="optimized")
        assert robot_bad._stage_outcomes[0].ok is False

        # 3. Baseline mode delegates cleanly to sd.Robot.place without TypeError on extra kwargs
        delegated = {}

        def fake_sd_place(self_arg, *args, **kwargs):
            delegated["kwargs"] = kwargs
            yield {"baseline_place": True}

        monkeypatch.setattr(sd.Robot, "place", fake_sd_place)
        _run_drop([0.0, -0.42], 0.0, mode="baseline")
        assert delegated["kwargs"]["hover"] == pytest.approx(blocks_wuji.TRAY_HOVER)
        assert "check_yaw" not in delegated["kwargs"]

    def test_sort_blocks_empty_plan_returns_cleanly(self):
        robot, _, _ = self._make_stub_robot({})
        robot.env = SimpleNamespace(BOXES=("box_0", "box_1"), groups=[{"box_0": [], "box_1": []}])
        assert list(blocks_wuji._sort_blocks_raw(robot.env, robot)) == []
        assert robot.finished is False

    def test_pick_named_block_stream_limited_keeps_hand_closed_and_rate_limited(self, monkeypatch):
        lim_hand = np.tile(np.array([-0.5, 1.5], dtype=float), (20, 1))
        lim_arm = np.tile(np.array([-2.0, 2.0], dtype=float), (7, 1))
        q_init = np.zeros(7, dtype=float)
        h_init = np.zeros(20, dtype=float)

        def _make_arm(side: str):
            data = SimpleNamespace(
                soft_joint_pos_limits=np.expand_dims(lim_arm, axis=0),
                joint_pos=np.expand_dims(np.zeros(27, dtype=float), axis=0),
            )
            return SimpleNamespace(
                arm_key=f"{side}_arm_joint_state",
                grip_key=f"{side}_ee_joint_state",
                cols=list(range(7)),
                key=SimpleNamespace(data=data),
                q=lambda: q_init.copy(),
                robot=SimpleNamespace(
                    hand_limits=lambda: lim_hand.copy(),
                    gripper_joint_indices=list(range(7, 27)),
                ),
            )

        left_arm, right_arm = _make_arm("left"), _make_arm("right")
        closed_vec = np.full(20, 0.45, dtype=float)
        open_vec = np.zeros(20, dtype=float)

        def fake_hand_joints(raw):
            out = dict(raw)
            for a in (left_arm, right_arm):
                if a.grip_key in out:
                    g = float(out[a.grip_key][0])
                    out[a.grip_key] = (closed_vec + (open_vec - closed_vec) * np.clip(g, 0.0, 1.0)).tolist()
            return out

        robot = SimpleNamespace(arms=[left_arm, right_arm], hand_joints=fake_hand_joints)
        # Simulate _pick_named_block_raw ending while holding closed (g=0.1) with no finish/release
        raw_stream = [
            {
                "left_arm_joint_state": np.zeros(7),
                "right_arm_joint_state": np.zeros(7),
                "left_ee_joint_state": [0.1],
                "right_ee_joint_state": [1.0],
            }
            for _ in range(15)
        ]
        limited = list(blocks_wuji.stream_limited(SimpleNamespace(), robot, raw_stream))
        assert len(limited) >= len(raw_stream)
        # Final flushed left hand stays closed (~0.405 rad, NOT released to 0.0 rad)
        final_left_hand = np.asarray(limited[-1]["left_ee_joint_state"], dtype=float)
        assert float(np.mean(final_left_hand)) > 0.35
        # Every consecutive 20D hand step obeys HAND_RATE_MAX
        prev_h = h_init
        for act in limited:
            cur_h = np.asarray(act["left_ee_joint_state"], dtype=float)
            assert float(np.max(np.abs(cur_h - prev_h))) <= blocks_wuji.HAND_RATE_MAX + 1e-6
            prev_h = cur_h


class TestPhase1ProbeFixes:
    """Unit tests for Phase 1 probe fixes: small_prism pitch-44 guard, tier-2 yaw-offset rescue, and tray slots."""

    def test_small_prism_height_blocks_shallow_pitches_and_keeps_steep_without_dz(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        robot = object.__new__(blocks_wuji.WujiPinchRobot)
        robot.env = SimpleNamespace()
        rot = Rotation.from_euler("z", np.radians(-20.0 - 90.0))
        bottom = 0.750
        height = 0.0215  # wood_block_small_prism
        top = bottom + height
        robot.object = lambda label: (
            np.array([-0.16, -0.45, (bottom + top) / 2]),
            rot,
            np.array([0.04, 0.03, height]),
            bottom,
            top,
        )
        base_grip_z = (bottom + top) / 2
        robot.grip_z = lambda b, t: base_grip_z
        seen_pitches: set[int] = set()

        def fake_eval(point, rot_t):
            pitch_deg = int(round(float(np.degrees(np.arcsin(np.clip(-rot_t.as_matrix()[2, 0], -1.0, 1.0))))))
            seen_pitches.add(pitch_deg)
            if pitch_deg in (44, 50):
                return 0.01, 0.2, np.zeros(7)
            if pitch_deg == 72:
                return 0.05, 1.0, np.zeros(7)
            return 2.5, 9.0, np.zeros(7)

        arm = SimpleNamespace(arm_key="left_arm_joint_state", evaluate_pose=fake_eval)
        robot.arm_for = lambda x: arm
        captured = {}

        def fake_pick_with_hand(self, arm_in, label, hand, grip, ext, narrow, bot, lift, close, *, open_width=None):
            captured["pitch"] = round(float(np.degrees(np.arcsin(np.clip(-hand.as_matrix()[2, 0], -1.0, 1.0)))))
            captured["grip_z"] = float(grip[2])
            captured["open_width"] = open_width
            if False:
                yield {}
            return ("ok",)

        monkeypatch.setattr(blocks_wuji.WujiPinchRobot, "_pick_with_hand", fake_pick_with_hand)
        list(
            robot.pick(
                "block_0",
                lift=0.08,
                across=1,
                prefer={"left_arm_joint_state": np.radians(-90.0)},
                period=np.pi,
            )
        )
        assert 44 not in seen_pitches
        assert 50 not in seen_pitches
        assert captured["pitch"] == 72
        assert captured["grip_z"] == pytest.approx(base_grip_z)
        assert captured["open_width"] is None

    def test_tier2_yaw_offset_rescue_triggers_only_when_exact_yaw_unreachable(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        robot = object.__new__(blocks_wuji.WujiPinchRobot)
        robot.env = SimpleNamespace()
        # YAW_PERIOD=180 block with across=1 at +4 / -176 deg (dead zone at exact yaw)
        rot = Rotation.from_euler("z", np.radians(4.0 - 90.0))
        bottom = 0.750
        height = 0.0215
        top = bottom + height
        robot.object = lambda label: (
            np.array([0.132, -0.509, (bottom + top) / 2]),
            rot,
            np.array([0.04, 0.03, height]),
            bottom,
            top,
        )
        robot.grip_z = lambda b, t: (b + t) / 2

        def fake_eval(point, rot_t):
            pitch_deg = float(np.degrees(np.arcsin(np.clip(-rot_t.as_matrix()[2, 0], -1.0, 1.0))))
            yaw_deg = float(np.degrees((rot_t * blocks_wuji._top_rot_pitch(pitch_deg).inv()).as_euler("zyx")[0]))
            # Reachable ONLY with -15 deg offset around -176 deg (= +169 deg) at pitch 60 deg
            if abs(pitch_deg - 60.0) < 1.0 and abs(((yaw_deg - 169.0 + 180.0) % 360.0) - 180.0) < 2.0:
                return 0.05, 0.8, np.zeros(7)
            return 2.2, 8.0, np.zeros(7)

        arm = SimpleNamespace(arm_key="right_arm_joint_state", evaluate_pose=fake_eval)
        robot.arm_for = lambda x: arm
        captured = {}

        def fake_pick_with_hand(self, arm_in, label, hand, grip, ext, narrow, bot, lift, close, *, open_width=None):
            captured["pitch"] = round(float(np.degrees(np.arcsin(np.clip(-hand.as_matrix()[2, 0], -1.0, 1.0)))))
            captured["open_width"] = open_width
            if False:
                yield {}
            return ("ok",)

        monkeypatch.setattr(blocks_wuji.WujiPinchRobot, "_pick_with_hand", fake_pick_with_hand)
        list(
            robot.pick(
                "block_2",
                lift=0.08,
                across=1,
                prefer={"right_arm_joint_state": np.radians(90.0)},
                period=np.pi,
            )
        )
        # Even at pitch == 60 deg, non-zero yaw_off enters _pick_with_hand with widened open_width
        assert captured["pitch"] == 60
        assert captured["open_width"] is not None
        assert captured["open_width"] > 0.030
        assert captured["open_width"] <= 0.030 + blocks_wuji.FALLBACK_YAW_OPEN_PAD_MAX

    def test_select_tray_slot_prefers_near_for_same_side_and_far_for_cross_midline(self):
        # Cross-midline (right arm +0.16 -> box_0 -0.045) gets far slot 0
        free0 = [0, 1]
        assert blocks_wuji._select_tray_slot(free0, 0.16, -0.045) == 0
        assert free0 == [1]
        # Same-side (left arm -0.16 -> box_0 -0.045) gets near slot 1
        free1 = [0, 1]
        assert blocks_wuji._select_tray_slot(free1, -0.16, -0.045) == 1
        assert free1 == [0]
        # When both blocks share a side, second call takes remaining slot cleanly
        assert blocks_wuji._select_tray_slot(free1, -0.16, -0.045) == 0
        assert free1 == []
        # Empty list fallback returns 0
        assert blocks_wuji._select_tray_slot([], 0.16, -0.045) == 0

    def test_place_in_tray_uses_yaw_fallback_when_default_pose_unreachable(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        placed = []

        class StubArm:
            arm_key = "right_arm_joint_state"

            def pose(self):
                return np.zeros(3), sd.TOP_ROT

            def evaluate_pose(self, pt, rot_t):
                yaw_deg = float(np.degrees((rot_t * sd.TOP_ROT.inv()).as_euler("zyx")[0]))
                # Default PATTERN_PLACE_YAW (+90 deg) unreachable; +75 deg (-15 deg offset) reachable
                if abs(((yaw_deg - 75.0 + 180.0) % 360.0) - 180.0) < 2.0:
                    return 0.15, 0.6, np.zeros(7)
                return 2.4, 5.0, np.zeros(7)

        arm = StubArm()

        def fake_place(arm_in, held, offset, grip_h, open_c, close_c, xy, surface, **kw):
            placed.append(held)
            if False:
                yield {}

        blk = (np.array([0.15, -0.42, 0.765]), Rotation.identity(), np.array([0.03] * 3), 0.75, 0.78)
        robot = SimpleNamespace(
            env=SimpleNamespace(),
            object=lambda label: blk,
            place=fake_place,
        )
        monkeypatch.setattr(sd, "layout_entry", lambda env, label: {"category": "wood_block_cube"})
        monkeypatch.setattr(sd, "PATTERN_PLACE_YAW", {"right_arm_joint_state": np.radians(90.0)})
        grasp = (
            arm,
            Rotation.from_euler("z", np.radians(169.0)) * blocks_wuji._top_rot_pitch(78.0),
            np.zeros(3),
            0.015,
            0.8,
            0.2,
        )
        list(blocks_wuji._place_in_tray(robot, grasp, np.array([-0.045, -0.45]), 0.775, "block_1"))
        assert len(placed) == 1
        final_pitch_deg = float(np.degrees(np.arcsin(np.clip(-placed[0].as_matrix()[2, 0], -1.0, 1.0))))
        final_yaw_deg = float(np.degrees((placed[0] * sd.TOP_ROT.inv()).as_euler("zyx")[0]))
        assert final_pitch_deg == pytest.approx(60.0, abs=0.5)
        assert abs(((final_yaw_deg - 75.0 + 180.0) % 360.0) - 180.0) < 2.0

    def test_rotated_open_width_uses_true_bbox_projection(self):
        # 40 x 30 x 21.5 mm small_prism at 22 deg: 30*cos(22) + 40*sin(22) = 42.80 mm (not 30/cos(22)=32.36 mm)
        ext = np.array([0.040, 0.030, 0.0215])
        w22 = blocks_wuji._rotated_open_width(ext, across=1, yaw_off_rad=np.radians(22.0))
        expected = 0.030 * np.cos(np.radians(22.0)) + 0.040 * np.sin(np.radians(22.0))
        assert w22 == pytest.approx(expected, abs=1e-4)
        assert w22 > 0.042
        # Capped by ext[across] + FALLBACK_YAW_OPEN_PAD_MAX at large offset (35 deg -> 47.5 mm > 45 mm cap)
        w35 = blocks_wuji._rotated_open_width(ext, across=1, yaw_off_rad=np.radians(35.0))
        assert w35 == pytest.approx(0.030 + blocks_wuji.FALLBACK_YAW_OPEN_PAD_MAX, abs=1e-6)

    def test_tier2_yaw_offset_rejects_sloppy_22deg_and_keeps_clean_22deg(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        def _run_case(miss_at_22: float) -> dict[str, object]:
            robot = object.__new__(blocks_wuji.WujiPinchRobot)
            robot.env = SimpleNamespace()
            rot = Rotation.from_euler("z", np.radians(-23.0 - 90.0))
            bottom, height = 0.750, 0.015
            robot.object = lambda label: (
                np.array([-0.124, -0.455, bottom + height / 2]),
                rot,
                np.array([0.030, 0.030, height]),
                bottom,
                bottom + height,
            )
            robot.grip_z = lambda b, t: (b + t) / 2

            def fake_eval(point, rot_t):
                pitch_deg = float(np.degrees(np.arcsin(np.clip(-rot_t.as_matrix()[2, 0], -1.0, 1.0))))
                yaw_deg = float(np.degrees((rot_t * blocks_wuji._top_rot_pitch(pitch_deg).inv()).as_euler("zyx")[0]))
                # Only -45 deg (yaw_off -22) is below 1.0; exact yaw (-23) misses 2.31
                if abs(pitch_deg - 60.0) < 1.0 and abs(((yaw_deg - (-45.0) + 180.0) % 360.0) - 180.0) < 2.0:
                    return miss_at_22, 2.0, np.zeros(7)
                return 2.31, 10.5, np.zeros(7)

            arm = SimpleNamespace(arm_key="left_arm_joint_state", evaluate_pose=fake_eval)
            robot.arm_for = lambda x: arm
            captured: dict[str, object] = {"fallback": False}

            def fake_pick_with_hand(self, arm_in, label, hand, grip, ext, narrow, bot, lift, close, *, open_width=None):
                captured["fallback"] = True
                captured["open_width"] = open_width
                if False:
                    yield {}
                return ("ok",)

            def fake_sd_pick(self, label, lift, close, across, prefer, period, arm):
                captured["sd_pick_prefer"] = prefer
                if False:
                    yield {}
                return ("ok",)

            monkeypatch.setattr(blocks_wuji.WujiPinchRobot, "_pick_with_hand", fake_pick_with_hand)
            monkeypatch.setattr(sd.Robot, "pick", fake_sd_pick)
            list(
                robot.pick(
                    "block_0",
                    lift=0.08,
                    across=1,
                    prefer={"left_arm_joint_state": np.radians(-90.0)},
                    period=np.pi,
                )
            )
            return captured

        # Unreachable ±15 deg (miss=1.76 > 1.0) must NOT be accepted even if < exact miss (2.31)
        unreach15 = _run_case(1.76)
        assert unreach15["fallback"] is False
        assert "sd_pick_prefer" in unreach15
        # Sloppy ±22 deg (miss=0.41 > REACH_CLEAN_TOL=0.35, like sshp L4 half_cylinder) is rejected -> exact yaw
        sloppy = _run_case(0.41)
        assert sloppy["fallback"] is False
        assert "sd_pick_prefer" in sloppy
        # Clean ±22 deg (miss=0.03 <= REACH_CLEAN_TOL, like pick L1 / scol L6 b2 / sshp L7) is accepted
        clean = _run_case(0.03)
        assert clean["fallback"] is True
        assert clean["open_width"] == pytest.approx(
            0.030 * np.cos(np.radians(22.0)) + 0.030 * np.sin(np.radians(22.0)), abs=1e-4
        )


PHASE2_TASKS = (
    ("g1d_push_block_to_zone", "push_block_to_zone_actions"),
    ("g1d_assemble_block_arch", "assemble_block_arch_actions"),
    ("g1d_copy_block_row_by_card", "copy_block_row_by_card_actions"),
)


class TestPhase2WujiPluginsAndExperts:
    @pytest.mark.parametrize(("task", "fn_name"), PHASE2_TASKS)
    def test_phase2_plugins_registered_and_policy_approved(self, task, fn_name):
        plugin_name = f"{task}_wuji_hand2_1"
        mod = importlib.import_module(f"scripts.datagen.plugins.{plugin_name}")
        base_mod = importlib.import_module(f"scripts.datagen.plugins.{task}")
        assert mod.TASK == task
        assert mod.ACCEPTANCE == base_mod.ACCEPTANCE
        assert mod.STEP_LIM == base_mod.STEP_LIM
        assert mod.TAIL == base_mod.TAIL
        assert mod.HOLD == base_mod.HOLD
        assert callable(mod.audit)
        assert task in blocks_wuji.DEMOS
        assert blocks_wuji.DEMOS[task] is getattr(blocks_wuji, fn_name)
        assert plugin_name in dexhand_policy.OPTIMIZED_PLUGINS
        assert "wuji_hand2_1" in dexhand_policy.OPTIMIZED_PLUGINS[plugin_name]
        assert f"scripts.datagen.plugins.{plugin_name}" in early_abort.BLOCK_INTERMEDIATE
        assert f"scripts.datagen.plugins.{plugin_name}" in early_abort.DEXHAND_STAGE_PLUGINS

        d_opt = dexhand_policy.evaluate(
            task, plugin_name, "g1d_blocks_studio_wuji_hand2_1_with_glove", hand="wuji_hand2_1", environ={}
        )
        assert d_opt.ok and d_opt.status == "optimized" and d_opt.expert_mode == "optimized"
        d_base = dexhand_policy.evaluate(
            task,
            plugin_name,
            "g1d_blocks_studio_wuji_hand2_1_with_glove",
            hand="wuji_hand2_1",
            environ={dexhand_policy.EXPERT_MODE_ENV: "baseline"},
        )
        assert not d_base.ok

    def test_phase2_stream_limited_produces_54d_actions(self):
        arm_lim = np.tile(np.array([-2.5, 2.5]), (7, 1))
        hand_lim = np.tile(np.array([-1.0, 1.8]), (20, 1))

        def _arm_stub(arm_key: str, grip_key: str) -> SimpleNamespace:
            return SimpleNamespace(
                arm_key=arm_key,
                grip_key=grip_key,
                cols=list(range(7)),
                q=lambda: np.zeros(7, dtype=float),
                key=SimpleNamespace(
                    data=SimpleNamespace(
                        soft_joint_pos_limits=np.expand_dims(arm_lim, 0),
                        joint_pos=np.zeros((1, 27), dtype=float),
                    )
                ),
                robot=SimpleNamespace(
                    hand_limits=lambda: hand_lim,
                    gripper_joint_indices=list(range(7, 27)),
                ),
            )

        left_arm = _arm_stub("left_arm_joint_state", "left_ee_joint_state")
        right_arm = _arm_stub("right_arm_joint_state", "right_ee_joint_state")
        env = SimpleNamespace()
        robot = SimpleNamespace(
            arms=[left_arm, right_arm],
            hand_joints=lambda raw: {
                "left_arm_joint_state": raw["left_arm_joint_state"],
                "right_arm_joint_state": raw["right_arm_joint_state"],
                "left_ee_joint_state": [float(raw["left_ee_joint_state"][0])] * 20,
                "right_ee_joint_state": [float(raw["right_ee_joint_state"][0])] * 20,
            },
        )
        raw_seq = [
            {
                "left_arm_joint_state": np.full(7, 0.05),
                "right_arm_joint_state": np.full(7, -0.05),
                "left_ee_joint_state": [0.0],
                "right_ee_joint_state": [1.0],
            }
        ]
        streamed = list(blocks_wuji.stream_limited(env, robot, raw_seq))
        assert len(streamed) >= 1
        for act in streamed:
            dim = (
                len(act["left_arm_joint_state"])
                + len(act["left_ee_joint_state"])
                + len(act["right_arm_joint_state"])
                + len(act["right_ee_joint_state"])
            )
            assert dim == 54

    def test_wuji_push_z_clears_table_and_strikes_below_com(self):
        table = 0.750
        low = blocks_wuji.WUJI_BLOCKS.low  # 0.004 m
        # 30 mm cube: lowest tip >= table + 3 mm, strike center <= table + 10 mm (< 15 mm COM)
        z_cube = blocks_wuji._wuji_push_z(table, 0.030, low)
        assert z_cube - low >= table + blocks_wuji.WUJI_PUSH_TABLE_CLEAR - 1e-9
        assert z_cube <= table + 0.010 + 1e-9
        assert z_cube < table + 0.015
        # 15 mm tile: lowest tip >= table + 3 mm, strike center well below 15 mm top
        z_tile = blocks_wuji._wuji_push_z(table, 0.015, low)
        assert z_tile - low >= table + blocks_wuji.WUJI_PUSH_TABLE_CLEAR - 1e-9
        assert z_tile < table + 0.012

    def test_select_push_hand_rot_uses_steep_only_fallback(self, monkeypatch):
        monkeypatch.setattr(
            sd,
            "PATTERN_PLACE_YAW",
            {"left_arm_joint_state": np.radians(-90.0), "right_arm_joint_state": np.radians(90.0)},
        )
        seen_pitches: list[float] = []

        def fake_eval(point, rot_t):
            pitch_deg = float(np.degrees(np.arcsin(np.clip(-rot_t.as_matrix()[2, 0], -1.0, 1.0))))
            seen_pitches.append(round(pitch_deg, 1))
            if abs(pitch_deg - 72.0) < 1.0:
                return 0.15, 0.5, np.zeros(7)
            return 1.8, 3.0, np.zeros(7)

        arm = SimpleNamespace(arm_key="left_arm_joint_state", evaluate_pose=fake_eval)
        rot = blocks_wuji._select_push_hand_rot(
            arm,
            np.array([-0.15, -0.45, 0.76]),
            np.array([-0.05, -0.45, 0.76]),
            np.array([1.0, 0.0]),
        )
        chosen_pitch = float(np.degrees(np.arcsin(np.clip(-rot.as_matrix()[2, 0], -1.0, 1.0))))
        assert chosen_pitch == pytest.approx(72.0, abs=0.5)
        # Never probes shallow (< 60 deg) pitches at tabletop height
        assert all(p >= 59.5 for p in seen_pitches)
        # Closing axis (local Y) stays perpendicular to push_dir (+X)
        closing_xy = rot.as_matrix()[:2, 1]
        assert abs(float(np.dot(closing_xy, np.array([1.0, 0.0])))) < 1e-6

    def test_push_block_to_zone_raw_parks_idle_pushes_closed_and_emits_stage_ok(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        from scripts.dexhands import hand_registry as hr

        spec = hr.get_dexhand_spec("wuji_hand2_1")
        rig = SimpleNamespace(normalize_qpos=lambda q: np.asarray(q, dtype=float))
        ctx = clp.ClosedLoopHandContext(rig=rig, tactile_bridge=None, spec=spec, side="left", step_budget=1000)

        left_arm = SimpleNamespace(
            arm_key="left_arm_joint_state",
            grip_key="left_ee_joint_state",
            robot=SimpleNamespace(asset_name="g1d_wuji_hand2_1_with_glove"),
            pose=lambda: (np.array([0.0, -0.45, 0.76]), sd.TOP_ROT),
            grasp_point=lambda: np.array([-0.04, -0.45, 0.76]),
            evaluate_pose=lambda pt, rot: (0.1, 0.5, np.zeros(7)),
        )
        right_arm = SimpleNamespace(
            arm_key="right_arm_joint_state",
            grip_key="right_ee_joint_state",
            robot=SimpleNamespace(asset_name="g1d_wuji_hand2_1_with_glove"),
        )
        block_pos = [np.array([-0.11, -0.45, 0.765])]
        moves: list[list[tuple[Any, ...]]] = []
        parked: list[str] = []
        done_calls: list[tuple[str, float]] = []
        recorded_stages: list[clp.PrimitiveOutcome] = []

        def fake_move(arm, keys):
            moves.append(list(keys))
            # Simulate block advancing toward zone (0.0, -0.45) on each push segment
            if len(keys) == 1 and keys[0][0][2] < 0.80:
                block_pos[0] = np.array([min(0.0, block_pos[0][0] + 0.04), -0.45, 0.765])
            yield {"move": len(keys)}

        def fake_park(arm):
            parked.append(arm.arm_key)
            yield {"park": arm.arm_key}

        def fake_atomic_done(robot, arm, table):
            done_calls.append((arm.arm_key, float(table)))
            yield {"done": arm.arm_key}

        robot = SimpleNamespace(
            arms=[left_arm, right_arm],
            home={
                "left_arm_joint_state": (np.array([-0.16, -0.40, 0.90]), sd.TOP_ROT),
                "right_arm_joint_state": (np.array([0.16, -0.40, 0.90]), sd.TOP_ROT),
            },
            lm=SimpleNamespace(get_instance_pose=lambda env_idx, label: (np.array([0.0, -0.45, 0.7503]), None)),
            arm_for=lambda x: left_arm if x < 0 else right_arm,
            object=lambda label: (block_pos[0], Rotation.identity(), np.array([0.03, 0.03, 0.03]), 0.75, 0.78),
            move=fake_move,
            park_arm=fake_park,
            _mode=lambda: "optimized",
            _pinch_for=lambda r: blocks_wuji.WUJI_BLOCKS,
            _scalar_to_joints=lambda a, g: np.zeros(20),
            _record_stage=lambda arm_key, out: recorded_stages.append(out),
            closed_loop_contexts={"left_arm_joint_state": ctx},
        )
        monkeypatch.setattr(sd, "atomic_done", fake_atomic_done)
        monkeypatch.setattr(
            sd,
            "PATTERN_PLACE_YAW",
            {"left_arm_joint_state": np.radians(-90.0), "right_arm_joint_state": np.radians(90.0)},
        )

        list(blocks_wuji._push_block_to_zone_raw(SimpleNamespace(), robot))
        assert parked == ["right_arm_joint_state"]
        assert len(moves) >= 3  # engage + push segments + straight-up retract
        # Every push & retract command keeps WUJI_PUSH_CLOSE_CMD (0.0) so fingers never snag/flick block
        for key_list in moves:
            for _pt, _rot, grip_cmd, _steps in key_list:
                assert grip_cmd == pytest.approx(blocks_wuji.WUJI_PUSH_CLOSE_CMD)
        # Final move before atomic_done retracts straight up to hover_z
        assert moves[-1][-1][0][2] == pytest.approx(0.75 + blocks_wuji.WUJI_PUSH_HOVER)
        assert done_calls == [("left_arm_joint_state", 0.75)]
        assert any(o.stage == "place_release" and o.ok and o.code == "E_OK" for o in recorded_stages)

    def test_select_push_hand_rot_biases_yaw_outward_for_torso_clearance(self, monkeypatch):
        monkeypatch.setattr(
            sd,
            "PATTERN_PLACE_YAW",
            {"left_arm_joint_state": np.radians(-90.0), "right_arm_joint_state": np.radians(90.0)},
        )

        # Simulate right arm pushing across midline (-X, slightly +Y -> base yaw ~ +80 deg):
        # yaws < +105 deg crowd the torso at end_pt (roll_out=0.14, yaw_in=0.70);
        # outward-biased yaw >= +110 deg clears torso (roll_out=0.26, yaw_in=0.45).
        def fake_eval(point, rot_t):
            yaw_deg = float(np.degrees((rot_t * sd.TOP_ROT.inv()).as_euler("zyx")[0]))
            if point[0] < 0.02 and yaw_deg < 105.0:
                return 0.05, 0.5, np.array([0.2, -0.14, 0.70, 0.15, -1.1, 0.3, 0.0])
            return 0.05, 0.4, np.array([0.2, -0.26, 0.45, 0.15, -1.1, 0.2, 0.0])

        arm = SimpleNamespace(arm_key="right_arm_joint_state", evaluate_pose=fake_eval)
        push_dir = np.array([-0.985, 0.174])  # ~170 deg -> base yaw ~ +80 deg
        rot = blocks_wuji._select_push_hand_rot(
            arm,
            np.array([0.14, -0.46, 0.76]),
            np.array([-0.01, -0.44, 0.76]),
            push_dir,
            hover_z=0.83,
        )
        chosen_yaw = float(np.degrees((rot * sd.TOP_ROT.inv()).as_euler("zyx")[0]))
        assert chosen_yaw >= 105.0
        # Should pick the smallest outward offset (+30 deg -> ~+110 deg), not jump to +50 deg
        assert chosen_yaw == pytest.approx(110.0, abs=1.5)

    def test_push_block_to_zone_raw_realigns_on_stall_and_stops_within_stop_dist(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        left_arm = SimpleNamespace(
            arm_key="left_arm_joint_state",
            grip_key="left_ee_joint_state",
            robot=SimpleNamespace(asset_name="g1d_wuji_hand2_1_with_glove"),
            pose=lambda: (np.array([-0.06, -0.45, 0.76]), sd.TOP_ROT),
            grasp_point=lambda: np.array([-0.06, -0.45, 0.76]),
            evaluate_pose=lambda pt, rot: (0.05, 0.3, np.zeros(7)),
        )
        right_arm = SimpleNamespace(
            arm_key="right_arm_joint_state",
            grip_key="right_ee_joint_state",
            robot=SimpleNamespace(asset_name="g1d_wuji_hand2_1_with_glove"),
        )
        block_pos = [np.array([-0.08, -0.45, 0.765])]
        push_count = {"n": 0}
        realign_lifts = {"n": 0}

        def fake_move(arm, keys):
            if len(keys) == 1 and keys[0][0][2] < 0.80:
                push_count["n"] += 1
                # First push stalls (0 mm movement); second push after realign lands 15.3 mm from zone (<= 17 mm stop,
                # matching ep6 cylinder landing distance without triggering a destructive final micro-push)
                if push_count["n"] >= 2:
                    block_pos[0] = np.array([-0.0153, -0.45, 0.765])
            elif len(keys) == 1 and keys[0][0][2] >= 0.80 and push_count["n"] == 1:
                realign_lifts["n"] += 1
            yield {"move": len(keys)}

        robot = SimpleNamespace(
            arms=[left_arm, right_arm],
            home={
                "left_arm_joint_state": (np.array([-0.16, -0.40, 0.90]), sd.TOP_ROT),
                "right_arm_joint_state": (np.array([0.16, -0.40, 0.90]), sd.TOP_ROT),
            },
            lm=SimpleNamespace(get_instance_pose=lambda env_idx, label: (np.array([0.0, -0.45, 0.7503]), None)),
            arm_for=lambda x: left_arm if x < 0 else right_arm,
            object=lambda label: (block_pos[0], Rotation.identity(), np.array([0.03, 0.03, 0.03]), 0.75, 0.78),
            move=fake_move,
            park_arm=lambda arm: iter(()),
            _mode=lambda: "baseline",
            _pinch_for=lambda r: blocks_wuji.WUJI_BLOCKS,
        )
        monkeypatch.setattr(sd, "atomic_done", lambda r, a, t: iter(()))
        monkeypatch.setattr(
            sd,
            "PATTERN_PLACE_YAW",
            {"left_arm_joint_state": np.radians(-90.0), "right_arm_joint_state": np.radians(90.0)},
        )

        list(blocks_wuji._push_block_to_zone_raw(SimpleNamespace(), robot))
        assert realign_lifts["n"] == 1  # stall triggered lift-and-realign
        assert push_count["n"] == 2  # stopped cleanly once dist (15.3 mm) <= WUJI_PUSH_STOP_DIST (17 mm)

    def test_select_push_hand_rot_steeper_pitch_rescues_torso_crowded_top_rot(self, monkeypatch):
        monkeypatch.setattr(
            sd,
            "PATTERN_PLACE_YAW",
            {"left_arm_joint_state": np.radians(-90.0), "right_arm_joint_state": np.radians(90.0)},
        )

        # At 60 deg (sd.TOP_ROT), every yaw reaches (miss=0.05 <= 1.0) but crowds torso (tier=2);
        # at 72 deg steeper pitch, perpendicular yaw clears torso cleanly (tier=0).
        top60_zz = float(sd.TOP_ROT.as_matrix()[2, 2])

        def fake_eval(point, rot_t):
            # Tool-Z dot world-Z is invariant to Z-yaw and uniquely identifies pitch (60 deg vs 72/75/78 deg).
            if abs(float(rot_t.as_matrix()[2, 2]) - top60_zz) < 1e-3:
                return 0.05, 0.5, np.array([0.2, -0.14, 0.72, 0.15, -1.1, 0.3, 0.0])
            return 0.05, 0.4, np.array([0.2, -0.25, 0.40, 0.15, -1.1, 0.2, 0.0])

        arm = SimpleNamespace(arm_key="right_arm_joint_state", evaluate_pose=fake_eval)
        rot = blocks_wuji._select_push_hand_rot(
            arm,
            np.array([0.14, -0.46, 0.78]),
            np.array([-0.01, -0.44, 0.78]),
            np.array([-1.0, 0.0]),
            hover_z=0.85,
        )
        # Must adopt steeper fallback pitch instead of sticking with torso-crowded 60 deg
        assert abs(float(rot.as_matrix()[2, 2]) - top60_zz) > 1e-2

    def test_select_push_hand_rot_picks_minimum_abs_yaw_offset(self, monkeypatch):
        monkeypatch.setattr(
            sd,
            "PATTERN_PLACE_YAW",
            {"left_arm_joint_state": np.radians(-90.0), "right_arm_joint_state": np.radians(90.0)},
        )

        # Base yaw is +90 deg (push_dir = [-1, 0]).
        # Suppose -10 deg (+80 deg) AND +30 deg (+120 deg) are both tier-0, while 0 deg and +10 deg crowd torso.
        # Ascending |offset| order must pick -10 deg (+80 deg), not +30 deg (+120 deg).
        def fake_eval(point, rot_t):
            yaw_deg = float(np.degrees((rot_t * sd.TOP_ROT.inv()).as_euler("zyx")[0]))
            if abs(yaw_deg - 80.0) < 2.0 or yaw_deg >= 118.0:
                return 0.05, 0.4, np.array([0.2, -0.26, 0.42, 0.15, -1.1, 0.2, 0.0])
            return 0.05, 0.5, np.array([0.2, -0.14, 0.70, 0.15, -1.1, 0.3, 0.0])

        arm = SimpleNamespace(arm_key="right_arm_joint_state", evaluate_pose=fake_eval)
        rot = blocks_wuji._select_push_hand_rot(
            arm,
            np.array([0.14, -0.45, 0.76]),
            np.array([-0.01, -0.45, 0.76]),
            np.array([-1.0, 0.0]),
            hover_z=0.83,
        )
        chosen_yaw = float(np.degrees((rot * sd.TOP_ROT.inv()).as_euler("zyx")[0]))
        assert chosen_yaw == pytest.approx(80.0, abs=1.5)

    def test_assemble_block_arch_raw_normalizes_lintel_pitch_and_tracks_axis_yaw(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        left_arm = SimpleNamespace(
            arm_key="left_arm_joint_state",
            grip_key="left_ee_joint_state",
            pose=lambda: (np.array([-0.15, -0.45, 0.85]), blocks_wuji._top_rot_pitch(78.0)),
        )
        right_arm = SimpleNamespace(
            arm_key="right_arm_joint_state",
            grip_key="right_ee_joint_state",
            pose=lambda: (np.array([0.15, -0.45, 0.85]), sd.TOP_ROT),
        )
        # Pillars placed with slight 6 deg tilt in their axis to verify live axis_rad tracking
        axis_expected = float(np.arctan2(0.005, 0.050))
        objects = {
            "pillar_left": (
                np.array([-0.16, -0.44, 0.765]),
                Rotation.identity(),
                np.array([0.03, 0.03, 0.03]),
                0.75,
                0.78,
            ),
            "pillar_right": (
                np.array([0.16, -0.44, 0.765]),
                Rotation.identity(),
                np.array([0.03, 0.03, 0.03]),
                0.75,
                0.78,
            ),
            "lintel": (
                np.array([-0.15, -0.48, 0.7575]),
                Rotation.identity(),
                np.array([0.09, 0.03, 0.015]),
                0.75,
                0.765,
            ),
        }
        picks: list[tuple[str, float]] = []
        pillar_places: list[tuple[str, np.ndarray, float]] = []
        lintel_places: list[dict[str, Any]] = []
        asides: list[str] = []
        done_calls: list[str] = []

        def fake_atomic_pick(robot, label, lift=sd.LIFT):
            picks.append((label, float(lift)))
            arm = left_arm if objects[label][0][0] < 0 else right_arm
            # Simulate a 78 deg steep fallback pick on the 15 mm lintel
            hand = blocks_wuji._top_rot_pitch(78.0) if label == "lintel" else sd.TOP_ROT
            yield {"pick": label}
            return (arm, hand, np.zeros(3), 0.015, 0.8, 0.2)

        def fake_place_turned(robot, grasp, target_xy, surface, label):
            pillar_places.append((label, np.asarray(target_xy, float), float(surface)))
            if label == "pillar_left":
                objects["pillar_left"] = (
                    np.array([-0.025, -0.4225, 0.765]),
                    Rotation.identity(),
                    np.array([0.03, 0.03, 0.03]),
                    0.75,
                    0.78,
                )
            elif label == "pillar_right":
                objects["pillar_right"] = (
                    np.array([0.025, -0.4175, 0.765]),
                    Rotation.identity(),
                    np.array([0.03, 0.03, 0.03]),
                    0.75,
                    0.78,
                )
            yield {"place_turned": label}

        def fake_place(
            arm, hand, offset, grip_h, open_cmd, close_cmd, xy, surface, carry=48, label=None, hover=sd.HOVER, **kw
        ):
            lintel_places.append(
                {
                    "arm": arm.arm_key,
                    "hand": hand,
                    "open_cmd": open_cmd,
                    "xy": np.asarray(xy, float),
                    "surface": float(surface),
                    "hover": float(hover),
                    "label": label,
                    "target_yaw": kw.get("target_yaw"),
                }
            )
            yield {"place_lintel": label}

        robot = SimpleNamespace(
            arms=[left_arm, right_arm],
            home={
                "left_arm_joint_state": (np.array([-0.16, -0.40, 0.90]), sd.TOP_ROT),
                "right_arm_joint_state": (np.array([0.16, -0.40, 0.90]), sd.TOP_ROT),
            },
            arm_for=lambda x: left_arm if x < 0 else right_arm,
            object=lambda label: objects[label],
            place=fake_place,
            send_aside=lambda arm, pt, n: asides.append(arm.arm_key),
            park_arm=lambda arm: iter(()),
        )
        monkeypatch.setattr(sd, "atomic_pick", fake_atomic_pick)
        monkeypatch.setattr(sd, "place_turned", fake_place_turned)
        monkeypatch.setattr(sd, "atomic_done", lambda r, a, t: (done_calls.append(a.arm_key), iter(()))[1])
        monkeypatch.setattr(sd, "layout_entry", lambda env, label: {"category": "wood_block_plank"})
        monkeypatch.setattr(
            sd,
            "PATTERN_PLACE_YAW",
            {"left_arm_joint_state": np.radians(-90.0), "right_arm_joint_state": np.radians(90.0)},
        )

        list(blocks_wuji._assemble_block_arch_raw(SimpleNamespace(), robot))
        assert [p[0] for p in pillar_places] == ["pillar_left", "pillar_right"]
        assert pillar_places[0][1] == pytest.approx([-0.025, -0.42])
        assert pillar_places[1][1] == pytest.approx([0.025, -0.42])
        # Lintel pick uses dynamic lift clearing the 30 mm pillars
        lintel_pick = [p for p in picks if p[0] == "lintel"][0]
        assert lintel_pick[1] == pytest.approx(sd.HOVER + 0.030)
        assert len(lintel_places) == 1
        lp = lintel_places[0]
        assert lp["xy"] == pytest.approx([0.0, -0.42])
        assert lp["surface"] == pytest.approx(0.78)
        assert lp["open_cmd"] == pytest.approx(sd.TURNED_RELEASE)
        assert lp["hover"] == pytest.approx(blocks_wuji.ARCH_LINTEL_HOVER)
        assert lp["target_yaw"] == pytest.approx(axis_expected)
        # Placement pitch normalized back to 60 deg TOP_ROT (not 78 deg fallback pick pitch)
        placed_pitch = float(np.degrees(np.arcsin(np.clip(-lp["hand"].as_matrix()[2, 0], -1.0, 1.0))))
        assert placed_pitch == pytest.approx(60.0, abs=0.5)
        assert len(asides) == 2
        assert done_calls == ["left_arm_joint_state"]

    def test_wuji_place_target_yaw_compensates_toward_axis_not_zero(self):
        from scipy.spatial.transform import Rotation

        from scripts.dexhands import hand_registry as hr

        spec = hr.get_dexhand_spec("wuji_hand2_1")
        ctx = clp.ClosedLoopHandContext(rig=None, tactile_bridge=None, spec=spec, side="left", step_budget=300)
        ctx.held = True
        robot = object.__new__(blocks_wuji.WujiPinchRobot)
        robot.expert_mode = "optimized"
        robot.closed_loop_contexts = {"left_arm_joint_state": ctx}
        robot.repair_policies = {}
        robot.stage_monitors = {}
        robot.stage_attribution_records = []
        robot._stage_outcomes = []
        robot._pick_start_z = {"lintel": 0.7575}
        robot._block_period = {"lintel": np.pi}
        robot.step = 80
        robot.env = SimpleNamespace(task_name="g1d_assemble_block_arch", step_lim=2200)

        arm = SimpleNamespace(
            arm_key="left_arm_joint_state",
            grip_key="left_ee_joint_state",
            grasp_point=lambda: np.array([0.0, -0.42, 0.85]),
            reach_error=lambda pt, rot: 0.1,
            robot=SimpleNamespace(asset_name="g1d_wuji_hand2_1_with_glove"),
        )
        axis_rad = float(np.radians(8.0))
        # Lintel is already aligned with axis_rad (+8 deg): hover yaw comp must NOT rotate it back to 0 deg!
        robot.object = lambda label: (
            np.array([0.0, -0.42, 0.81]),
            Rotation.from_euler("z", axis_rad),
            np.array([0.09, 0.03, 0.015]),
            0.78,
            0.795,
        )
        moves: list[list[tuple[Any, ...]]] = []

        def fake_move(a, keys):
            moves.append(list(keys))
            yield {"m": len(keys)}

        robot.move = fake_move
        hand = Rotation.from_euler("z", np.radians(-90.0) + axis_rad) * sd.TOP_ROT
        list(
            robot.place(
                arm,
                hand,
                np.zeros(3),
                0.010,
                sd.TURNED_RELEASE,
                0.2,
                np.array([0.0, -0.42]),
                0.78,
                label="lintel",
                hover=blocks_wuji.ARCH_LINTEL_HOVER,
                target_yaw=axis_rad,
            )
        )
        # Only 2 move batches (hover + descend/release/retract); zero spurious yaw-comp turn
        assert len(moves) == 2
        assert robot.stage_attribution_records[-1]["yaw_slip_deg"] == pytest.approx(0.0, abs=1e-2)
        assert robot.stage_attribution_records[-1]["accepted"] is True

    def test_copy_block_row_by_card_raw_orders_inner_to_outer_with_wuji_row_step(self, monkeypatch):
        from scipy.spatial.transform import Rotation

        from scripts.datagen.plugins import _block_intermediate as bi_plugin
        from scripts.objects import block_intermediate as bi

        assert bi_plugin.ROW_GAP[0] < blocks_wuji.WUJI_ROW_STEP < bi_plugin.ROW_GAP[1]

        left_arm = SimpleNamespace(arm_key="left_arm_joint_state", grip_key="left_ee_joint_state")
        right_arm = SimpleNamespace(arm_key="right_arm_joint_state", grip_key="right_ee_joint_state")
        # 4-block row: block_0/block_1 on left side, block_2/block_3 on right side
        objects = {
            "block_0": (np.array([-0.16, -0.44, 0.765]), Rotation.identity(), np.array([0.03, 0.03, 0.03]), 0.75, 0.78),
            "block_1": (np.array([-0.14, -0.48, 0.765]), Rotation.identity(), np.array([0.03, 0.03, 0.03]), 0.75, 0.78),
            "block_2": (np.array([0.14, -0.44, 0.765]), Rotation.identity(), np.array([0.03, 0.03, 0.03]), 0.75, 0.78),
            "block_3": (np.array([0.16, -0.48, 0.765]), Rotation.identity(), np.array([0.03, 0.03, 0.03]), 0.75, 0.78),
        }
        placed: list[tuple[str, np.ndarray]] = []
        asides: list[str] = []
        finished = {"flag": False}

        def fake_atomic_pick(robot, label, lift=sd.LIFT):
            arm = left_arm if objects[label][0][0] < 0 else right_arm
            yield {"pick": label}
            return (arm, sd.TOP_ROT, np.zeros(3), 0.015, 0.8, 0.2)

        def fake_place_turned(robot, grasp, target_xy, surface, label):
            placed.append((label, np.asarray(target_xy, float)))
            yield {"place": label}

        def fake_finish():
            finished["flag"] = True
            yield {"finish": True}

        robot = SimpleNamespace(
            arms=[left_arm, right_arm],
            home={
                "left_arm_joint_state": (np.array([-0.16, -0.40, 0.90]), sd.TOP_ROT),
                "right_arm_joint_state": (np.array([0.16, -0.40, 0.90]), sd.TOP_ROT),
            },
            arm_for=lambda x: left_arm if x < 0 else right_arm,
            object=lambda label: objects[label],
            send_aside=lambda arm, pt, n: asides.append(arm.arm_key),
            finish=fake_finish,
            park_arm=lambda arm: iter(()),
        )
        env = SimpleNamespace(pattern_of=lambda idx: bi.ROW_PATTERNS[6])  # 4-block train pattern
        monkeypatch.setattr(sd, "atomic_pick", fake_atomic_pick)
        monkeypatch.setattr(sd, "place_turned", fake_place_turned)

        list(blocks_wuji._copy_block_row_by_card_raw(env, robot))
        # Left arm places block_1 (inner slot -0.024) BEFORE block_0 (outer slot -0.072);
        # Right arm places block_2 (inner slot +0.024) BEFORE block_3 (outer slot +0.072).
        assert [lbl for lbl, _ in placed] == ["block_1", "block_0", "block_2", "block_3"]
        slot_by_lbl = {lbl: xy for lbl, xy in placed}
        xs = [slot_by_lbl[f"block_{i}"][0] for i in range(4)]
        gaps = [xs[i + 1] - xs[i] for i in range(3)]
        assert all(g == pytest.approx(blocks_wuji.WUJI_ROW_STEP, abs=1e-4) for g in gaps)
        assert len(asides) == 2
        assert finished["flag"] is True

    @pytest.mark.parametrize(("task", "fn_name"), PHASE2_TASKS)
    def test_phase2_plugin_episode_wires_stage_callback_and_summary(self, task, fn_name, monkeypatch):
        plugin_mod = importlib.import_module(f"scripts.datagen.plugins.{task}_wuji_hand2_1")
        ep = object.__new__(plugin_mod.Episode)
        ep.env = SimpleNamespace(
            task_name=task,
            robot_manager=SimpleNamespace(
                robot_list=[SimpleNamespace(type="target", asset_name="g1d_wuji_hand2_1_with_glove")]
            ),
        )
        ep.task = task
        ep.meta = {"task": task}
        ep.last = True
        ep.last_progress = 1.0
        ep.max_progress = 1.0
        ep.max_lift = 0.002
        ep.expert_mode = dexhand_policy.resolve_expert_mode({})
        ep.dexhand_stage_outcomes = []
        ep.stage_runner = None
        ep._gen = None

        closed = {"flag": False}
        called = {}

        def fake_gen(env, *, expert_mode=None):
            called["expert_mode"] = expert_mode
            outcome = clp.PrimitiveOutcome(ok=True, stage="place_release", code="E_OK", detail="ok", steps_used=1)
            summary = SimpleNamespace(
                ok=True,
                stages_ordered=list(bpd.PINCH_STAGES),
                passes_used=1,
                retries=0,
                steps_used=12,
                step_budget=1000,
                first_failed_stage=None,
                terminal_code="E_OK",
                history=[outcome],
                last_outcomes={"place_release": outcome},
            )
            env._dexhand_stage_callback(summary, [outcome])
            try:
                yield {"dummy": [0.0]}
            finally:
                closed["flag"] = True

        monkeypatch.setattr(blocks_wuji, fn_name, fake_gen)
        gen = ep.actions()
        assert next(gen) == {"dummy": [0.0]}
        out = ep.summary()
        assert closed["flag"] is True
        assert called["expert_mode"] == "optimized"
        assert out["hand_name"] == "g1d_wuji_hand2_1_with_glove"
        assert out["expert_mode"] == "optimized"
        assert out["stage_attribution"]["ok"] is True
        assert out["stage_attribution"]["terminal_code"] == "E_OK"
