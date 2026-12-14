"""GPU smoke for the G1-D body: drive the waist, the lift and (g1d_mobile) the chassis through EvalEnv.take_action with
the arms held, and check the measured joints, the torso pose and the reset. Run two episodes (the second starts by
checking that the reset put the body back):

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.:XPolicyLab EVAL_NUM=2 python scripts/g1d/body_probe.py \
        --env_cfg_type g1d_mobile --task_name g1d_general_pickup --seed 0

Each episode prints one `[body_probe] {...}` JSON line and passes (success) only if every check holds.
"""

import json

import numpy as np

from env.robot_manager.robot_class.g1d_sysid import body_sysid_profile, expected_axis_displacement
from scripts.g1d.scripted_demo import main as run

WAIST, LIFT = [0.3, 0.2], 0.1  # rad (yaw, pitch); m above the start height
BACK, TURN = -0.3, 0.3  # m/s, rad/s for 2 s each; backwards, the table is ahead
episodes = []


def eval_one_episode(TASK_ENV, model_client):
    rm = TASK_ENV.robot_manager
    robot = next(r for r in rm.robot_list if hasattr(r, "body_dims"))
    sysid_on = robot._sysid_enabled() if hasattr(robot, "_sysid_enabled") else False
    prof = body_sysid_profile(sysid_on)
    dt = getattr(rm, "control_dt", 1 / 300)

    def body():
        return rm.get_body_state(robot, env_idx_list=[0])[0]

    def torso():
        return rm.get_link_pose(robot, "torso_link", env_idx_list=[0], is_relative=True)[0]

    obs = TASK_ENV.get_obs()
    hold = {k: obs["state"][k] for k in ("left_arm_joint_state", "right_arm_joint_state")}
    hold.update({k: [1.0] for k in ("left_ee_joint_state", "right_ee_joint_state")})
    start, start_torso = body(), torso()
    checks = {
        "reset_lift_m": abs(start["lift_joint_state"][0] - (episodes[0] if episodes else start["lift_joint_state"][0])),
    }
    if robot.mobile:
        checks["reset_base_pose"] = float(np.abs(start["base_pose"]).max())
    episodes.append(start["lift_joint_state"][0])

    def act(steps, **body_cmd):
        for _ in range(steps):
            TASK_ENV.take_action({**hold, **body_cmd})
            TASK_ENV.get_obs()  # streams the camera frames into the episode videos

    # Stay well inside g1d_general_pickup's 240-step episode limit (50 + 36 + 50 + 18 + 50 + 15 = 219 steps).
    lift = start["lift_joint_state"][0] + LIFT
    act(50, lift_joint_state=[lift])  # 0.1 m at 77 mm/s takes ~1.30 s (39 steps)
    checks["lift_m"] = abs(body()["lift_joint_state"][0] - lift)
    checks["torso_rise_m"] = abs(torso()[2] - start_torso[2] - LIFT)
    for i in range(1, 31):  # ramp over 1 s like a policy would
        act(1, waist_joint_state=list(np.multiply(WAIST, i / 30)))  # the lift holds its last command
    act(6, waist_joint_state=WAIST)  # 0.2 s settle for real waist PD (kp=80/500, kd=3/12)
    checks["waist_rad"] = float(np.abs(np.subtract(body()["waist_joint_state"], WAIST)).max())
    checks["lift_held_m"] = abs(body()["lift_joint_state"][0] - lift)
    if robot.mobile:
        before = torso()
        drive_steps = 50  # 50 / 30 s
        drive_s = drive_steps / 30.0
        act(drive_steps, base_velocity=[BACK, 0.0])
        moved = body()["base_pose"]
        expected_back = expected_axis_displacement(BACK, drive_s, prof.linear, dt=dt)
        checks["back_m"] = abs(moved[0] - expected_back)
        checks["torso_follows_m"] = abs(np.linalg.norm(torso()[:2] - before[:2]) - abs(moved[0]))
        act(18)  # 0.60 s brake to stop (real sysid: 0.14 s dead time + 0.25 s decel + lag ~ 0.47 s)
        checks["back_stopped_mps"] = float(np.abs(body()["base_velocity"]).max())
        yaw_before = body()["base_pose"][2]
        act(drive_steps, base_velocity=[0.0, TURN])
        expected_turn = expected_axis_displacement(TURN, drive_s, prof.angular, dt=dt)
        checks["turn_rad"] = abs((body()["base_pose"][2] - yaw_before) - expected_turn)
        act(15)  # 0.50 s brake (real sysid angular: 0.10 s dead time + 0.073 s decel + lag ~ 0.25 s)
        checks["stopped_mps"] = float(np.abs(body()["base_velocity"]).max())
    arms = TASK_ENV.get_obs()["state"]
    checks["arm_drift_rad"] = float(max(np.abs(np.subtract(arms[k], hold[k])).max() for k in hold if "arm" in k))
    try:
        TASK_ENV.validate_action_dict({**hold, "base_velocity": [0.0, 0.0]})
        checks["base_key_accepted"] = robot.mobile
    except ValueError:
        checks["base_key_accepted"] = not robot.mobile
    # Tolerances: joint tracking 0.01 rad / 2 mm, chassis 3 cm and 0.05 rad vs sysid response curve, reset 1 mm.
    limits = dict(waist_rad=0.01, lift_m=0.002, lift_held_m=0.002, torso_rise_m=0.002, back_m=0.03, turn_rad=0.05)
    limits.update(torso_follows_m=0.01, back_stopped_mps=0.01)
    limits.update(stopped_mps=0.01, arm_drift_rad=0.02, reset_lift_m=0.001, reset_base_pose=0.001)
    passed = all(v if isinstance(v, bool) else v <= limits[k] for k, v in checks.items())
    print(
        "[body_probe] "
        + json.dumps(
            dict(
                passed=passed,
                body_sysid=bool(sysid_on),
                **{k: v if isinstance(v, bool) else round(float(v), 5) for k, v in checks.items()},
            )
        )
    )
    TASK_ENV.success[0], TASK_ENV.end_flag[0] = passed, True


if __name__ == "__main__":
    run(policy_module="scripts.g1d.body_probe")
