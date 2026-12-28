from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from env.robot_manager.robot_class.g1d import LIFT_LIMITS, WAIST_LIMITS, G1DLeft
from scripts.datagen import collect, export, motion
from scripts.g1d import scripted_demo as demo

ROOT = Path(__file__).resolve().parents[1]


def test_g1d_body_targets_clips_to_urdf_limits():
    robot = G1DLeft.__new__(G1DLeft)
    robot.mobile = False
    robot.body_sysid = False  # Test raw URDF bounds independently of per-step lift speed limiting.
    pos, vel = robot.body_targets(
        {"waist_joint_state": [9.0, -5.0], "lift_joint_state": [1.5]},
        target=np.zeros(4),
        q=np.zeros(4),
        dt=1 / 30,
    )
    np.testing.assert_allclose(pos[:2], [WAIST_LIMITS[0, 1], WAIST_LIMITS[1, 0]])
    np.testing.assert_allclose(pos[2:], [LIFT_LIMITS[1] / 2, LIFT_LIMITS[1] / 2])
    np.testing.assert_allclose(vel, np.zeros(4))

    pos_low, _ = robot.body_targets(
        {"waist_joint_state": [-9.0, 9.0], "lift_joint_state": [-0.3]},
        target=np.zeros(4),
        q=np.zeros(4),
        dt=1 / 30,
    )
    np.testing.assert_allclose(pos_low[:2], [WAIST_LIMITS[0, 0], WAIST_LIMITS[1, 1]])
    np.testing.assert_allclose(pos_low[2:], [0.0, 0.0])


def test_wholebody_env_cfgs_enable_body_states_and_fix_base():
    for name in (
        "g1d_wb.yml",
        "g1d_beans_rigid_wb.yml",
    ):
        cfg = yaml.safe_load((ROOT / "env_cfg" / name).read_text(encoding="utf-8"))
        assert cfg["observation"]["robot"]["body_states"] is True
        assert "mobile" not in cfg["config"]["robot"]
        if "beans_rigid" in name:
            assert cfg["config"]["sim"] == "g1d_beans_rigid_sim"


def test_plan_body_posture_adapts_lift_and_pitch_with_clearance():
    # High table (1.00 m): raises lift, stays upright
    high = demo.plan_body_posture(target_y=-0.35, target_z=1.02, table_top_z=1.00)
    assert high["waist_joint_state"][0] == 0.0
    assert high["waist_joint_state"][1] == 0.0
    assert high["lift_joint_state"][0] > 0.25

    # Low table (0.50 m) + deep target: lift bottoms out at 0.0, waist pitches forward within safe vision limit
    low_deep = demo.plan_body_posture(target_y=-0.10, target_z=0.52, table_top_z=0.50)
    assert low_deep["lift_joint_state"][0] == 0.0
    assert 0.1 < low_deep["waist_joint_state"][1] <= demo.REAL_WAIST_PITCH_MAX
    # Torso shoulder height clears table_top_z + 0.05
    hip_z = 0.5355 + low_deep["lift_joint_state"][0]
    assert hip_z + 0.45 * np.cos(low_deep["waist_joint_state"][1]) >= 0.50 + 0.05 - 1e-6


def test_wholebody_wdls_step_weights_and_speed_caps():
    # Simple synthetic 3D position Jacobian: arm moves X/Y/Z, pitch moves Y/Z, lift moves Z
    jac_arm = np.zeros((3, 7))
    jac_arm[0, 0] = 0.4
    jac_arm[1, 1] = 0.4
    jac_arm[2, 2] = 0.4
    jac_pitch = np.array([0.0, 0.45, -0.15])
    jac_lift = np.array([0.0, 0.0, 1.0])

    q_arm = np.zeros(7)
    lim_arm = np.tile([-1.5, 1.5], (7, 1))
    # Request a large vertical + forward error
    q_arm_next, q_pitch_next, q_lift_next = demo.wholebody_wdls_step(
        jac_arm,
        jac_pitch,
        jac_lift,
        err=np.array([0.0, 0.20, 0.20]),
        q_arm=q_arm,
        q_pitch=0.05,
        q_lift=0.10,
        lim_arm=lim_arm,
    )
    # Respects per-step speed caps
    assert abs(q_pitch_next - 0.05) <= demo.REAL_WAIST_VMAX / 30.0 + 1e-9
    assert abs(q_lift_next - 0.10) <= demo.REAL_LIFT_VMAX / 30.0 + 1e-9
    assert np.abs(q_arm_next - q_arm).max() <= demo.REAL_ARM_VMAX / 30.0 + 1e-9
    # Moves upward in lift and forward in pitch
    assert q_lift_next > 0.10
    assert q_pitch_next > 0.05


def test_collect_state_keys_16d_vs_19d_excludes_base():
    left = SimpleNamespace(
        type="target",
        arm_name="left_arm",
        gripper_name="left_ee",
        body_dims={"waist_joint_state": 2, "lift_joint_state": 1, "base_velocity": 2},
    )
    right = SimpleNamespace(type="target", arm_name="right_arm", gripper_name="right_ee")
    rm = SimpleNamespace(robot_list=[right, left], process_name=lambda n: f"{n}_joint_state")

    env_16 = SimpleNamespace(robot_manager=rm, obs_manager=SimpleNamespace(robot_cfg={"body_states": False}))
    assert collect.state_keys(env_16) == [
        "left_arm_joint_state",
        "left_ee_joint_state",
        "right_arm_joint_state",
        "right_ee_joint_state",
    ]

    env_19 = SimpleNamespace(robot_manager=rm, obs_manager=SimpleNamespace(robot_cfg={"body_states": True}))
    keys_19 = collect.state_keys(env_19)
    assert keys_19 == [
        "left_arm_joint_state",
        "left_ee_joint_state",
        "right_arm_joint_state",
        "right_ee_joint_state",
        "waist_joint_state",
        "lift_joint_state",
    ]
    assert "base_velocity" not in keys_19


def test_motion_summarize_and_worst_19d_decouples_body_from_arms():
    t = 31
    fps = 30.0
    arm_q = np.linspace(0.0, 0.3, t)[:, None] * np.ones((1, 7))  # 0.3 rad/s < 0.8
    grip_q = np.ones((t, 1))
    waist_ok = np.column_stack([np.zeros(t), np.linspace(0.0, 0.3, t)])  # 0.3 rad/s < 0.5
    lift_ok = np.linspace(0.05, 0.11, t)[:, None]  # 0.06 m/s < 0.0765

    states = {
        "left_arm_joint_state": arm_q,
        "left_ee_joint_state": grip_q,
        "right_arm_joint_state": arm_q,
        "right_ee_joint_state": grip_q,
        "waist_joint_state": waist_ok,
        "lift_joint_state": lift_ok,
    }
    arms = {"left_arm_joint_state": [f"l{i}" for i in range(7)], "right_arm_joint_state": [f"r{i}" for i in range(7)]}
    limits = {
        "left_arm_joint_state": [[-2.0, 2.0]] * 7,
        "right_arm_joint_state": [[-2.0, 2.0]] * 7,
        "waist_joint_state": demo.WAIST_URDF_LIMITS.tolist(),
        "lift_joint_state": demo.LIFT_URDF_LIMITS.tolist(),
    }

    summary = motion.summarize(states, states, fps, arms, limits)
    assert summary["violations"] == []
    assert set(summary["body"]) == {"waist_joint_state", "lift_joint_state"}
    assert "waist_joint_state" not in summary["grippers"]
    assert "lift_joint_state" not in summary["grippers"]

    flat = motion.worst(summary)
    assert np.isclose(flat["motion_cmd_speed_max"], 0.3, atol=1e-3)
    assert np.isclose(flat["motion_waist_cmd_speed_max"], 0.3, atol=1e-3)
    assert np.isclose(flat["motion_waist_pitch_span"], 0.3, atol=1e-3)
    assert np.isclose(flat["motion_lift_cmd_speed_max"], 0.06, atol=1e-3)
    assert np.isclose(flat["motion_lift_span"], 0.06, atol=1e-3)

    # Exceeding waist (0.8 rad/s > 0.5) and lift (0.15 m/s > 0.0765) flags separate body violations
    bad_actions = dict(
        states,
        waist_joint_state=np.column_stack([np.zeros(t), np.linspace(0.0, 0.8, t)]),
        lift_joint_state=np.linspace(0.05, 0.20, t)[:, None],
    )
    bad = motion.summarize(states, bad_actions, fps, arms, limits)
    kinds = {motion._violation_kind(v) for v in bad["violations"]}
    assert kinds == {"waist_speed", "lift_speed"}


def test_export_layout_key_and_card_19d():
    q_base = {
        "task": "g1d_pick_anything",
        "env_cfg": "g1d_wb",
        "config_name": "g1d",
        "layout_seed": 1,
        "instruction": "Pick the cup.",
        "physics_dt": 1 / 300,
        "acceptance_version": "pick_v1",
        "plugin": "scripts.datagen.plugins.g1d_pick_anything",
        "hold_frames": 30,
        "planned_poses": {"cup": [[0.1, -0.3, 0.72], [1, 0, 0, 0]]},
        "state_keys": [
            "left_arm_joint_state",
            "left_ee_joint_state",
            "right_arm_joint_state",
            "right_ee_joint_state",
            "waist_joint_state",
            "lift_joint_state",
        ],
        "init_body_state": {"waist_joint_state": [0.0, 0.0], "lift_joint_state": [0.05]},
    }
    q_other_lift = {**q_base, "init_body_state": {"waist_joint_state": [0.0, 0.15], "lift_joint_state": [0.25]}}
    assert export.layout_key(q_base) != export.layout_key(q_other_lift)

    readme = export.card(
        "g1d_wb_demo",
        {"revision": {"commit": "abc123", "dirty": False}},
        [(Path("ep0.hdf5"), q_base)],
        {"episodes": 1, "frames": 100, "fps": 30},
    )
    assert "g1d_wb19" in readme
    assert "waist_pitch" in readme and "lift_height" in readme


def test_current_body_state_uses_robot_object_signature():
    rb = SimpleNamespace(type="target", body_dims={"waist_joint_state": 2, "lift_joint_state": 1})
    calls = []

    def get_body_state(robot, env_idx_list=None):
        calls.append((robot, env_idx_list))
        assert robot is rb
        assert env_idx_list == [0]
        return {0: {"waist_joint_state": [0.0, 0.12], "lift_joint_state": [0.18], "base_velocity": [0.0, 0.0]}}

    env = SimpleNamespace(robot_manager=SimpleNamespace(robot_list=[rb], get_body_state=get_body_state))
    state = demo.current_body_state(env)
    assert calls == [(rb, [0])]
    assert state == {"waist_joint_state": [0.0, 0.12], "lift_joint_state": [0.18]}


def test_sync_steps_smoothly_limits_wholebody_waist_and_lift():
    from scripts.datagen import early_abort
    from scripts.datagen.plugins import (
        g1d_pour_beans_plus_limited as limited,
        g1d_pour_beans_plus_wholebody as wb_plugin,
    )

    assert wb_plugin.STEP_LIM == 2100
    assert "scripts.datagen.plugins.g1d_pour_beans_plus_wholebody" in early_abort.PLUS

    left_arm = SimpleNamespace(arm_key="left_arm_joint_state", grip_key="left_ee_joint_state")
    right_arm = SimpleNamespace(arm_key="right_arm_joint_state", grip_key="right_ee_joint_state")
    limiter = SimpleNamespace(
        arms=[left_arm, right_arm],
        q={"left_arm_joint_state": np.zeros(7), "right_arm_joint_state": np.zeros(7)},
        grip={"left_ee_joint_state": 1.0, "right_ee_joint_state": 1.0},
        body={"waist_joint_state": np.array([0.0, 0.0]), "lift_joint_state": np.array([0.05])},
        lim={
            "left_arm_joint_state": np.tile([-2.0, 2.0], (7, 1)),
            "right_arm_joint_state": np.tile([-2.0, 2.0], (7, 1)),
            "waist_joint_state": demo.WAIST_URDF_LIMITS.copy(),
            "lift_joint_state": demo.LIFT_URDF_LIMITS.copy(),
        },
        dq_max=demo.REAL_ARM_VMAX / 30.0,
        body_dq_max={"waist_joint_state": demo.REAL_WAIST_VMAX / 30.0, "lift_joint_state": demo.REAL_LIFT_VMAX / 30.0},
        asked=0.0,
        asked_grip=0.0,
        asked_waist=0.0,
        asked_lift=0.0,
    )
    action = {
        "left_arm_joint_state": np.zeros(7),
        "left_ee_joint_state": [1.0],
        "right_arm_joint_state": np.zeros(7),
        "right_ee_joint_state": [1.0],
        "waist_joint_state": [0.0, 0.20],
        "lift_joint_state": [0.15],
    }
    steps = list(limited.sync_steps(limiter, action))
    # 0.10 m lift at 0.0765/30 = 0.00255 m/step -> ceil(39.215) = 40 steps
    assert len(steps) == 40
    lifts = np.array([s["lift_joint_state"][0] for s in steps])
    waists = np.array([s["waist_joint_state"][1] for s in steps])
    assert np.all(np.abs(np.diff(np.r_[0.05, lifts])) <= demo.REAL_LIFT_VMAX / 30.0 + 1e-9)
    assert np.all(np.abs(np.diff(np.r_[0.0, waists])) <= demo.REAL_WAIST_VMAX / 30.0 + 1e-9)
    np.testing.assert_allclose(lifts[-1], 0.15)
    np.testing.assert_allclose(waists[-1], 0.20)


def test_wholebody_pour_beans_recipe_validates():
    import json

    from scripts.datagen import pour_beans_plus_layouts as layouts
    from scripts.objects.cup_pool import POOL

    recipe_path = ROOT / "scripts" / "datagen" / "recipes" / "g1d_pour_beans_plus_wholebody_v3_decoy.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    assert "Whole Body" in recipe["display_name"]
    assert recipe["plugin"] == "g1d_pour_beans_plus_wholebody"
    cups = layouts.Cups(
        json.loads(POOL.read_text(encoding="utf-8")),
        json.loads(layouts.GRASPS.read_text(encoding="utf-8")),
    )
    for k, st in enumerate(recipe["strata"]):
        layouts.check_stratum(st, cups)
        opts = layouts.recipe_layout_opts(recipe, k)
        assert opts["wholebody"] is not None
        assert opts["wholebody"]["table_top_z"] == [0.64, 0.98]
        assert opts["target_decoy"] == "side_by_side"
        assert opts["physics_preset"] == "pour_beans_default"
