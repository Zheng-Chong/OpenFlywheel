"""The g1d_pour_beans_plus expert from v7 on: scripted_demo's cup-to-cup pour (cup_to_cup_actions, plus_actions)
recording, as each action is yielded, every arm's step of the script (C2C_PHASES) into a `phase` dict, which plugin
g1d_pour_beans_plus_limited stores per frame as privileged/phase. Kept out of scripted_demo.py, which every other
expert's registered sources include and which therefore must not change for this task."""

import itertools

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.g1d.scripted_demo import (
    BODY_CLEAR,
    C2C_DRY,
    C2C_DRY_RATE,
    C2C_FLOW,
    C2C_LIFT,
    C2C_MEET_X,
    C2C_MEET_Y,
    C2C_PITCH,
    C2C_POUR,
    C2C_RAISE,
    C2C_RIM_DOWN,
    C2C_SETTLE,
    C2C_SETTLE_ERR,
    C2C_TILT,
    C2C_TILT_RATE,
    CUP_SLIDE,
    CUP_SPEED,
    HANDLE_PITCH,
    HOVER,
    LIP_CLEAR,
    LIP_GAIN,
    LIP_IN,
    LIP_SLACK,
    PLACE_BACK,
    PLACE_CLEAR,
    PLACE_OPEN,
    PLACE_RISE,
    PLUS_ACTION_DT,
    PLUS_AIM,
    PLUS_AIM_GAIN,
    PLUS_AIM_STEP,
    PLUS_CLEAR_MIN,
    PLUS_FORECAST,
    PLUS_HANDOVER,
    PLUS_LIFT,
    PLUS_LIFT_ACTS,
    PLUS_LIP_ACCEL,
    PLUS_LIP_NEAR,
    PLUS_LIP_RATE,
    PLUS_MOUTH,
    PLUS_PACE,
    PLUS_PACE_GRACE,
    PLUS_PACE_ONSET,
    PLUS_PLACE_ACTS,
    PLUS_PLACE_OPEN,
    PLUS_PREDICT_FALL,
    PLUS_PREDICT_PAD,
    PLUS_PREDICT_WARN,
    PLUS_ROLL_ACCEL,
    PLUS_SHAKE,
    PLUS_SHAKE_ACTS,
    PLUS_SHAKE_PERIOD,
    PLUS_SHAKES,
    PLUS_SLOW,
    PLUS_SLOW_RATE,
    PLUS_SPILL_BACK,
    PLUS_SPILL_CALM,
    PLUS_SPILL_DEPTH,
    PLUS_SPILL_DROP,
    PLUS_SPILL_FROM,
    PLUS_SPILL_LOWER,
    PLUS_STALL,
    PLUS_SURGE,
    PLUS_SURGE_GRAINS,
    PLUS_SURGE_MOUTH,
    PLUS_TALL,
    PLUS_WALL,
    PLUS_WEAK,
    RETURN_RATE,
    STEP_MARGIN,
    Arm,
    as_np,
    cup_grasp,
    flat_turn,
    from_wxyz,
    handle_grasp,
    handle_point,
    plus_due,
    plus_ease,
    plus_grip,
    plus_joint_step,
    plus_landing,
    plus_tilt,
    profile_grasp,
    role_grip,
    waypoints,
)
from scripts.objects import cup_profile, measuring_cup_shape as cup_shape, plastic_mug_shape as mug_shape

# the steps of cup_to_cup_actions, per arm (its `phase`): the pickup keys (rise: the source up to its pour height over
# its own place, the target holding at its raise; carry: to the mid-air points; descend: arrive_above), ready (the
# other arm still on its way), the pour (the target hand presents its cup throughout, clear included), the place keys
# (place=True; up only without profiles), parked (the other arm still placing) and hold (the plugin's TAIL)
C2C_PHASES = (
    "hover", "approach", "slide_in", "close", "raise", "rise", "carry", "descend", "ready", "settle",
    "roll", "pour", "shake", "upright", "present", "clear", "unwind",
    "up", "over", "down", "open", "retreat", "back", "parked", "hold",
)  # fmt: skip


def cup_to_cup_actions(
    env,
    pour_share=None,
    place=False,
    meet=None,
    lift=None,
    rim_down=None,
    dry_rate=C2C_DRY_RATE,
    carry_speed=CUP_SPEED,
    arrive_above=0.0,
    profiles=None,
    grips=None,
    phase=None,
):
    """Each arm side-grasps the cup on its side and lifts it; the target cup is held up in front of the chest and the
    source cup rolls about its rim lip over the target's mouth until `pour_share` (default C2C_POUR) of the beans have
    gone over; back upright. With `place`, both cups then go back down where they stood and the hands open and back
    off. `meet` (x to the target's side, y ahead; m) puts the target cup's mid-air axis relative to the robot base
    instead of at the world C2C_MEET point; `lift` (m) replaces the target kind's C2C_LIFT; `rim_down` overrides
    C2C_RIM_DOWN entries; `dry_rate` (rad per action) is the first roll's rate, up to C2C_DRY; `carry_speed` (m per
    action) the cups' carry speed; `arrive_above` (m): the source cup comes in this far above its pour start and then
    goes straight down to it. `profiles` ({label: (cup profile, scale)}, scripts/objects/cup_profile.py) takes each
    cup's grip, pitch, lift and cavity from its profile instead of its kind (cups of any shape); the cup frame is then
    the cup's root, its centre at axes[label]. `grips` ({label: {rim_down, pitch}}, with `profiles`) replaces a
    cup's grip height share and pitch (plus_grip, plus_tilt); {mode: "handle", handle} holds it by the handle
    (handle_grasp), a target with its axis at the meet point. `phase` (a dict) holds, when each action is yielded,
    the C2C_PHASES step it belongs to under each arm's key; it only records, the actions are the same without it."""
    pour_share = C2C_POUR if pour_share is None else pour_share
    rim_down = {**C2C_RIM_DOWN, **(rim_down or {})}
    lm = env.scene_manager.layout_manager
    fluid = lm.get_scene_object(0, lm.get_instance_name(0, "beans"))
    src0 = as_np(lm.get_instance_pose(0, label="source_cup")[0])
    tgt0 = as_np(lm.get_instance_pose(0, label="target_cup")[0])
    start_pos = {"source_cup": src0, "target_cup": tgt0}
    side = np.sign(src0[0])  # the source cup's side; the target is on the other one
    arms = [Arm(env, r) for r in env.robot_manager.robot_list if r.type == "target"]
    src_arm = min(arms, key=lambda a: abs(a.grasp_point()[0] - src0[0]))
    tgt_arm = next(a for a in arms if a is not src_arm)
    heights, kinds, turns, axes, pitches = {}, {}, {}, {}, {}
    grips = {label: (grips or {}).get(label) or {} for label in ("source_cup", "target_cup")}
    handles = {label: g["handle"] for label, g in grips.items() if g.get("mode") == "handle"}
    if profiles:
        s_cav, s_sc = profiles["source_cup"]
        need, s_pitch, most = plus_tilt(
            s_cav,
            (s_cav["top"] - s_cav["bottom"]) * s_sc > PLUS_TALL,
            HANDLE_PITCH if "source_cup" in handles else grips["source_cup"].get("pitch"),
        )
        print(f"[scripted_demo] source needs {need:.0f} deg of tilt: pitch {s_pitch}, roll to {most:.0f}")
        most = np.radians(most)
    for label, out in (("source_cup", side), ("target_cup", -side)) if profiles else ():
        cavity, scale = profiles[label]
        heights[label] = (cavity["top"] - cavity["bottom"]) * scale
        if label in handles:
            heights[label + "_grip"] = handle_point(cavity, scale, handles[label])[2] - cavity["bottom"] * scale
            pitches[label] = HANDLE_PITCH
        else:
            want_pitch = s_pitch if label == "source_cup" else grips[label].get("pitch")
            heights[label + "_grip"], pitches[label] = plus_grip(
                cavity, scale, grips[label].get("rim_down"), want_pitch
            )
        rot = from_wxyz(as_np(lm.get_instance_pose(0, label=label)[1]))
        kinds[label] = None
        turns[label] = flat_turn(rot, out) if lm.get_instance_name(0, label).startswith("measuring_cup") else 0.0
        axes[label] = np.r_[np.asarray(cavity["axis"]) * scale, (cavity["bottom"] + cavity["top"]) / 2 * scale]
    for label, out in (("source_cup", side), ("target_cup", -side)) if not profiles else ():
        name = lm.get_instance_name(0, label)
        bbox = lm.get_instance_bbox_vertices(name, 0)
        heights[label] = bbox[:, 2].max() - bbox[:, 2].min()
        kinds[label] = kind = next(c for c in rim_down if name.startswith(c))
        heights[label + "_grip"] = heights[label] - rim_down[kind]
        rot = from_wxyz(as_np(lm.get_instance_pose(0, label=label)[1]))
        turns[label] = flat_turn(rot, out) if kind == "measuring_cup" else 0.0
        circle = (lm.get_instance_metadata(0, label=label) or {}).get("active", {}).get("place", {}).get("up", {})
        center = circle.get("contact_circle", {}).get("center", (0.0, 0.0))  # cup axis in the cup (bbox centre) frame
        axes[label] = np.r_[center[0], center[1], 0.0]
    if profiles:
        lift = float(np.clip(PLUS_MOUTH - heights["target_cup"], *PLUS_LIFT)) if lift is None else lift
        grasps = [
            handle_grasp(lm, out, label, *profiles[label], handles[label])
            if label in handles
            else profile_grasp(lm, out, label, *profiles[label], heights[label + "_grip"], pitches[label], turns[label])
            for label, out in (("source_cup", side), ("target_cup", -side))
        ]
    else:
        lift = C2C_LIFT[kinds["target_cup"]] if lift is None else lift
        grasps = [
            cup_grasp(lm, out, label, heights[label + "_grip"], C2C_PITCH[kinds[label]], turns[label])
            for label, out in (("source_cup", side), ("target_cup", -side))
        ]
    (s_grip, s_hand, s_rim, s_r, s_open), (t_grip, t_hand, t_rim, t_r, t_open) = grasps
    height, t_height = heights["source_cup"], heights["target_cup"]
    up = heights["source_cup_grip"]  # pads above the cup bottom
    centre = axes["source_cup"] if profiles else np.zeros(3)  # of the source cup in its frame

    # the cup rolls about the fingers (the wrist roll); about world y the 35-deg-down hand runs the arm into its joint
    # limits within 15 deg, and fingers forward leave too little roll to empty the cup
    roll_axis = s_hand.apply([1.0, 0.0, 0.0])
    pour_dir = -side * np.cross(roll_axis, [0.0, 0.0, 1.0])  # the way the mouth tips: toward the target, slanted
    pour_dir /= np.linalg.norm(pour_dir)
    if meet is None:
        t_air = np.array([-side * C2C_MEET_X, C2C_MEET_Y, t_grip[2] + lift])
    else:
        root = src_arm.root()
        t_air = np.array([root[0] - side * meet[0], root[1] + meet[1], t_grip[2] + lift])
    if profiles or "target_cup" in handles:  # the target's axis goes there, not a handle or backed-off grip
        t_pos, t_quat = lm.get_instance_pose(0, label="target_cup")
        t_axis = as_np(t_pos) + from_wxyz(as_np(t_quat)).apply(np.r_[axes["target_cup"][:2], 0.0])
        t_air[:2] += (t_grip - t_axis)[:2]
    # source cup frame (origin at the bbox centre): its rim point that tips lowest, its bbox corners; the grasp point
    # and hand rotation in it, as planned until measured in mid-air (the cup sits lower or turned in the soft grip)
    lip_c = centre + np.r_[s_r * pour_dir[:2], height / 2]
    b_r = max(profiles["source_cup"][0]["body"]["r"]) * profiles["source_cup"][1] if profiles else s_r
    corners_c = centre + np.array(list(itertools.product((-b_r, b_r), (-b_r, b_r), (-height / 2, height / 2))))
    cup_rot, grasp_c, hand_rot = Rotation.identity(), centre + np.array([0.0, 0.0, up - height / 2]), s_hand
    if profiles or "source_cup" in handles:
        grasp_c = s_grip - src0
    aim, clear = 0.0, LIP_CLEAR  # lip target moved along the pour, height over the rim (the spill feedback)
    eased = [[aim, 0.0], [clear, 0.0]]  # the plus task's aim and clear as commanded (plus_ease), [value, rate] each

    def pour(theta, mouth, rim):
        """Source grasp point and hand rotation rolling the cup about its lip over the target mouth; the lip target."""
        tilt = Rotation.from_rotvec(-side * theta * roll_axis)
        rot = tilt * cup_rot
        low = rot.apply(corners_c - lip_c)[:, 2].min()
        a, c = (eased[0][0], eased[1][0]) if profiles else (aim, clear)
        lip = np.r_[mouth - (t_r - LIP_IN - a) * pour_dir[:2], rim + max(c, BODY_CLEAR - low)]
        return lip + rot.apply(grasp_c - lip_c), tilt * hand_rot, lip

    def carry(a, b):
        return max(int(np.ceil(np.linalg.norm(b - a) / carry_speed)), 12)

    s_start = pour(0.0, t_air[:2], t_rim + lift)[0]
    keys = []
    for grip, hand, opening, air in ((s_grip, s_hand, s_open, s_start), (t_grip, t_hand, t_open, t_air)):
        approach = grip - hand.apply([CUP_SLIDE, 0, 0])
        raised = grip + [0, 0, C2C_RAISE]
        # the source first rises to its pour height over its own place, then moves across: its bottom is then above
        # the target's rim (pour() keeps BODY_CLEAR), where a straight carry brushed the target cup in ~40% of the
        # ShenZhen episodes (2026-10-21)
        over = air + [0, 0, arrive_above if grip is s_grip else 0.0]
        high = np.r_[raised[:2], max(raised[2], over[2])] if grip is s_grip else raised
        keys.append(
            [
                (approach + [0, 0, HOVER], hand, opening, 54),
                (approach, hand, opening, 30),
                (grip, hand, opening, 40),  # slide in
                (grip, hand, 0, 15),  # close
                (raised, hand, 0, max(carry(grip, raised), PLUS_LIFT_ACTS if profiles else 0)),  # straight up first
                (high, hand, 0, carry(raised, high)),
                (over, hand, 0, carry(high, over)),
                *([(air, hand, 0, carry(over, air))] if arrive_above else []),
            ]
        )

    def cup(label):
        pos, quat = lm.get_instance_pose(0, label=label)
        return as_np(pos), from_wxyz(as_np(quat))

    def beans():
        return np.asarray(fluid.get_particle_positions()[0]).reshape(-1, 3) + fluid.init_pos

    def inside(label):
        """Per bean: inside the cup (cup frame, origin at the bbox centre): the measuring cups' and the mug's actual
        cavity (measuring-cup corners reach past the rim cylinder: beans left there read as poured), else the rim
        cylinder."""
        pos, rot = cup(label)
        if profiles:
            return cup_profile.in_cavity(beans(), pos, np.roll(rot.as_quat(), 1), *profiles[label])
        local = rot.inv().apply(beans() - pos)
        r, h = (s_r, height) if label == "source_cup" else (t_r, t_height)
        if kinds[label] == "measuring_cup":
            return cup_shape.in_cavity(local - cup_shape.origin_shift(h), h)
        if kinds[label] == "plastic_mug":
            return mug_shape.in_cavity(local - mug_shape.origin_shift())
        off = local - axes[label]
        return (np.hypot(off[:, 0], off[:, 1]) < r) & (np.abs(local[:, 2]) < h / 2)

    check = env.pour_check()
    step = 0
    last = {}  # each arm's last joint command

    def joints(arm, target):
        q = arm.ik(*target[:2], smooth=bool(profiles))
        if profiles and arm.arm_key in last:
            q = plus_joint_step(q, last[arm.arm_key])
        last[arm.arm_key] = q
        return q

    def act(src_target, tgt_target):
        nonlocal step
        if step % 10 == 0:
            tilt = np.degrees(np.arccos(cup("source_cup")[1].apply([0, 0, 1])[2]))
            print(
                f"[scripted_demo] {step:3d} err src {np.linalg.norm(src_arm.grasp_point() - src_target[0]):.3f}"
                f" tgt {np.linalg.norm(tgt_arm.grasp_point() - tgt_target[0]):.3f}"
                f" src {cup('source_cup')[0].round(3)} tgt {cup('target_cup')[0].round(3)} tilt {tilt:.0f}"
                f" left src {1 - inside('source_cup').mean():.0%} in tgt {inside('target_cup').mean():.0%}"
                f" check {env.reward_manager.call_func_parser(check, 0):.0f}",
                flush=True,
            )
        step += 1
        return {
            src_arm.arm_key: joints(src_arm, src_target),
            src_arm.grip_key: [float(src_target[2])],
            tgt_arm.arm_key: joints(tgt_arm, tgt_target),
            tgt_arm.grip_key: [float(tgt_target[2])],
        }

    def mark(src, tgt):
        if phase is not None:
            phase[src_arm.arm_key], phase[tgt_arm.arm_key] = src, tgt

    def named(keys, names):
        """The name of its key for each action waypoints() makes of `keys`."""
        return [name for name, key in zip(names, keys) for _ in range(key[3])]

    print(
        f"[scripted_demo] source {src0.round(3)} with {src_arm.arm_key} grip {s_grip.round(3)} open {s_open:.2f}"
        f" turn {turns['source_cup']:.0f};"
        f" target {as_np(lm.get_instance_pose(0, label='target_cup')[0]).round(3)} with {tgt_arm.arm_key}"
        f" grip {t_grip.round(3)} open {t_open:.2f} turn {turns['target_cup']:.0f}"
    )
    s_path = list(waypoints(src_arm.grasp_point(), src_arm.pose()[1], keys[0], bool(profiles)))
    t_path = list(waypoints(tgt_arm.grasp_point(), tgt_arm.pose()[1], keys[1], bool(profiles)))
    pickup_q = {}
    lift_done = sum(n for *_, n in keys[0][:5]), sum(n for *_, n in keys[1][:5])
    pickup_steps = ("hover", "approach", "slide_in", "close", "raise", "rise", "carry", "descend")
    s_names, t_names = named(keys[0], pickup_steps), named(keys[1], pickup_steps)
    for idx_p, (s, t) in enumerate(itertools.zip_longest(s_path, t_path), 1):
        mark(s_names[idx_p - 1] if s else "ready", t_names[idx_p - 1] if t else "ready")
        cmd = act(s or s_path[-1], t or t_path[-1])
        if idx_p == lift_done[0]:
            pickup_q[src_arm.arm_key] = src_arm.q()
        if idx_p == lift_done[1]:
            pickup_q[tgt_arm.arm_key] = tgt_arm.q()
        yield cmd

    hold = (t_air, t_hand, 0)
    fix = np.zeros(3)  # the cup keeps slipping a little: steer the actual lip over the actual target mouth
    handover = None  # the carry's last command less the pour's first at no roll (position, rotation vector), actions
    roll = [0.0, 0.0]  # the roll commanded and its rate (plus_ease)

    def steer(theta, jolt=0.0):
        nonlocal fix, handover
        if profiles:
            theta = plus_ease(roll, theta)
            for state, target in zip(eased, (aim, clear)):
                plus_ease(state, target, PLUS_LIP_ACCEL, PLUS_LIP_RATE)
        t_pos, t_rot = cup("target_cup")
        mouth = t_pos + t_rot.apply(axes["target_cup"] + [0.0, 0.0, t_height / 2])  # on the cup axis, not the bbox
        hand, hand_rot, lip_target = pour(theta, mouth[:2], mouth[2])
        if handover is None:
            handover = [np.zeros(3), np.zeros(3), PLUS_HANDOVER]
            if profiles:
                zero, zero_rot = pour(0.0, mouth[:2], mouth[2])[:2]
                handover = [s_air[0] - zero, (s_hand * zero_rot.inv()).as_rotvec(), 0]
        u = handover[2] / PLUS_HANDOVER
        ease = 1.0 - u * u * (3 - 2 * u)
        handover[2] = min(handover[2] + 1, PLUS_HANDOVER)
        if not ease:
            s_pos, s_rot = cup("source_cup")
            fix = np.clip(fix + LIP_GAIN * (lip_target - s_pos - s_rot.apply(lip_c)), -LIP_SLACK, LIP_SLACK)
        hand = hand + fix + ease * handover[0] + jolt * np.r_[pour_dir[:2], 0.0]
        return act((hand, Rotation.from_rotvec(ease * handover[1]) * hand_rot, 0), hold)

    s_air = (s_path[-1][0], s_hand, 0)
    mark("settle", "settle")
    for _ in range(C2C_SETTLE):
        if max(np.linalg.norm(a.grasp_point() - p[0]) for a, p in ((src_arm, s_air), (tgt_arm, hold))) < C2C_SETTLE_ERR:
            break
        yield act(s_air, hold)
    pos, cup_rot = cup("source_cup")
    grasp_c = cup_rot.inv().apply(src_arm.grasp_point() - pos)
    hand_rot = src_arm.pose()[1]
    toward = cup_rot.inv().apply(np.r_[pour_dir[:2], 0.0])[:2]  # the cup may have turned about its axis
    lip_c = centre + np.r_[s_r * toward / np.linalg.norm(toward), height / 2]
    print(
        f"[scripted_demo] source grasp point in the cup {grasp_c.round(3)}, planned z {centre[2] + up - height / 2:.3f}"
    )
    most = most if profiles else C2C_TILT
    returning = int(np.ceil(most / RETURN_RATE)) + STEP_MARGIN
    returning += int(2 * RETURN_RATE / PLUS_ROLL_ACCEL) + 1 if profiles else 0
    returning += PLUS_PLACE_ACTS if place and profiles else 0
    total = len(inside("source_cup"))
    if profiles:  # the stream the target mouth takes, in grains per action
        grain = getattr(fluid, "grain", None) or cup_profile.PBD_GRAIN
        t_cavity, t_scale = profiles["target_cup"]
        t_in = t_cavity["r"][-1] * t_scale
        sections = (2 * t_in / (6 * grain["volume"] / np.pi) ** (1 / 3)) ** 2
        surge_grains = float(np.clip(PLUS_SURGE_MOUTH * sections, *PLUS_SURGE_GRAINS))
        flow, surge = PLUS_WEAK * surge_grains / total, surge_grains / total
        print(f"[scripted_demo] target mouth takes {surge_grains:.1f} grains an action")
    else:  # a few large grains: a weak stream is no grain an action, a surge three
        flow, surge = max(C2C_FLOW, 0.5 / total), max(PLUS_SURGE, 2.5 / total)

    def fallen():
        """Per bean: spilled (out of both cups, under the target rim, off its mouth); its offset along the pour from
        the mouth centre."""
        pts = beans()
        t_pos, t_rot = cup("target_cup")
        mouth = t_pos + t_rot.apply(axes["target_cup"] + [0.0, 0.0, t_height / 2])
        off = pts[:, :2] - mouth[:2]
        out = ~inside("source_cup") & ~inside("target_cup") & (pts[:, 2] < mouth[2] - PLUS_SPILL_DROP)
        return out & (np.hypot(off[:, 0], off[:, 1]) > t_r), off @ pour_dir[:2]

    seen = [None, -1, None]  # bean positions at the last prediction, its step, its result

    def predicted():
        """Per falling bean: predicted to land off the target mouth (PLUS_PREDICT_PAD), or within PLUS_PREDICT_WARN of
        that; its landing's offset along the pour from the mouth centre. Once a step."""
        last, at, result = seen
        if step == at:
            return result
        pts = beans()
        vel = np.zeros_like(pts) if last is None else (pts - last) / ((step - at) * PLUS_ACTION_DT)
        t_pos, t_rot = cup("target_cup")
        mouth = t_pos + t_rot.apply(axes["target_cup"] + [0.0, 0.0, t_height / 2])
        free = ~inside("source_cup") & ~inside("target_cup") & (pts[:, 2] > mouth[2]) & (vel[:, 2] < -PLUS_PREDICT_FALL)
        off = plus_landing(pts, vel, mouth)
        reach = np.hypot(off[:, 0], off[:, 1]) - t_in - PLUS_PREDICT_PAD
        seen[:] = pts, step, (free & (reach > 0), free & (reach > -PLUS_PREDICT_WARN), off @ pour_dir[:2])
        return seen[2]

    went = [None, -1, 0.0]  # bean positions in the source frame (scale 1) at the last forecast, its step, its result

    def coming():
        """Share of the beans an action due to leave the source in the next PLUS_FORECAST actions. Once a step."""
        last, at, result = went
        if step == at:
            return result
        pos, rot = cup("source_cup")
        local = cup_profile.local_points(beans(), pos, np.roll(rot.as_quat(), 1), profiles["source_cup"][1])
        if last is not None:
            result = float(plus_due(local, last, step - at, *profiles["source_cup"]).sum()) / PLUS_FORECAST / total
        went[:] = local, step, result
        return result

    theta, prev, best, stall, shakes = 0.0, 0.0, 0.0, 0, 0
    leaked = gone = 1 - inside("source_cup").mean()  # gone: out of the source before the pour
    flagged = np.zeros(total, bool)  # beans predicted (or seen) off the target mouth (the plus task)
    if profiles:  # stray: out of both cups before the pour (a carry leak) or since through the source wall
        stray = ~inside("source_cup") & ~inside("target_cup")
        flagged |= stray
        was_in = [inside("source_cup")]

    def leak():
        """Mark the beans that left the source through its wall since the last call stray."""
        now_in = inside("source_cup")
        out = was_in[0] & ~now_in
        was_in[0] = now_in
        if out.any():
            pos, rot = cup("source_cup")
            s_cavity, s_scale = profiles["source_cup"]
            local = cup_profile.local_points(beans()[out], pos, np.roll(rot.as_quat(), 1), s_scale)
            stray[np.flatnonzero(out)[local[:, 2] < s_cavity["z"][-1] - PLUS_WALL]] = True

    edge, due, held = False, 0.0, [0, 0]  # a falling bean due near the target rim; coming(); actions held for each
    mark("roll", "present")
    while theta < C2C_DRY:
        theta = min(theta + dry_rate, C2C_DRY)
        yield steer(theta)
        prev = 1 - inside("source_cup").mean()
        if not profiles:
            continue
        s_pos, s_rot = cup("source_cup")
        if beans()[:, 2].max() > (s_pos + s_rot.apply(lip_c))[2] - PLUS_LIP_NEAR:  # a full cup runs early
            break
        leak()
        miss, due = predicted()[0] & ~stray, coming()
        if theta < PLUS_SPILL_FROM:
            leaked, flagged = prev, flagged | miss
        elif max(prev - leaked, due) > flow or (miss & ~flagged).any():
            break
    lowest = theta
    spilled, calm = (fallen()[0] | stray if profiles else None), 0
    onset, late, end = None, False, env.step_lim - returning  # the step PLUS_PACE_ONSET had gone; behind the pace
    if profiles:
        flagged |= spilled
    while (now := 1 - inside("source_cup").mean()) < pour_share and step < end:
        if profiles:
            onset = step if onset is None and now - gone >= PLUS_PACE_ONSET else onset
            if not late and onset is not None:
                late = now - gone < PLUS_PACE * (pour_share - gone) * (step - onset - PLUS_PACE_GRACE) / (end - onset)
                if late:
                    print(f"[scripted_demo] {step:3d} poured {now - gone:.0%}, behind the pace: only seen spills count")
            leak()
            new = (fell := fallen())[0] & ~spilled & ~stray
            spilled |= new
            miss, near, along = predicted()
            miss, near = miss & ~stray, near & ~stray
            ahead = new if late else (miss | new) & ~flagged  # predicted, or spilled unpredicted
            flagged |= miss | new
            edge, due = (False, 0.0) if late else (bool(near.any()), coming())
        if profiles and ahead.any() and theta >= PLUS_SPILL_FROM:
            off = float(np.where(miss, along, fell[1])[ahead].mean())
            if not calm:  # a new spell
                clear = max(clear - PLUS_SPILL_LOWER, PLUS_CLEAR_MIN)
                aim = float(np.clip(aim - np.clip(PLUS_AIM_GAIN * off, -PLUS_AIM_STEP, PLUS_AIM_STEP), *PLUS_AIM))
                floor = theta - PLUS_SPILL_DEPTH
            theta, calm = max(theta - PLUS_SPILL_BACK, floor, lowest), PLUS_SPILL_CALM
            print(
                f"[scripted_demo] {step:3d} {ahead.sum()} off the mouth ({(ahead & miss).sum()} predicted)"
                f" {off:+.3f} along the pour: tilt back to {np.degrees(theta):.0f}, lip {aim:+.3f} in,"
                f" {clear:.3f} over the rim"
            )
        rate = C2C_TILT_RATE * (PLUS_SLOW_RATE if profiles and theta > PLUS_SLOW else 1.0)
        if calm:
            calm -= 1
        elif max(now - prev, due) < flow and not edge:  # only while the stream (and the one coming) is weak, clear
            theta = min(theta + rate, most)
        elif profiles and now - prev > surge:  # and back while it surges: a slug splashes off the target mouth
            theta = max(theta - rate, lowest)
        elif edge:
            held[1] += 1
        elif due >= flow > now - prev:
            held[0] += 1
        prev = now
        best, stall = (now, 0) if now > best or theta < most else (best, stall + 1)
        if profiles and stall > PLUS_STALL:
            if shakes == PLUS_SHAKES:
                break
            shakes, stall = shakes + 1, 0
            mark("shake", "present")
            for k in range(1, PLUS_SHAKE_ACTS + 1):
                wave = np.sin(2 * np.pi * k / PLUS_SHAKE_PERIOD) * np.sin(np.pi * k / (PLUS_SHAKE_ACTS + 1))
                yield steer(theta, PLUS_SHAKE * wave)
        mark("pour", "present")
        yield steer(theta)
    if profiles:
        print(
            f"[scripted_demo] {step:3d} poured {now:.0%}: tilt held {held[0]} actions for the stream coming,"
            f" {held[1]} for beans due near the rim"
        )
    mark("upright", "present")
    while theta > 0:
        theta = max(theta - RETURN_RATE, 0.0)
        yield steer(theta)
    for _ in range(int(2 * RETURN_RATE / PLUS_ROLL_ACCEL) + 1 if profiles else 0):  # plus_ease catching up
        if not roll[0]:
            break
        yield steer(0.0)
    for _ in range(STEP_MARGIN):
        yield steer(0.0)
    if not place:
        return
    if profiles:
        # Rise clear of the target mouth first, then unwind each arm in joint space back to its healthy post-lift
        # configuration (where source_cup is already over its own desk spot above the target rim) before Cartesian
        # descent: otherwise after a 110-155 deg pour roll differential IK gets trapped in an elbow-up branch (g1d/1)
        s_now = src_arm.grasp_point()
        s_up = s_now + [0.0, 0.0, PLACE_RISE]
        mark("clear", "present")
        for pt, rt, gp in waypoints(s_now, src_arm.pose()[1], [(s_up, s_hand, 0, carry(s_now, s_up))], True):
            yield act((pt, rt, gp), hold)
        q_starts = {src_arm.arm_key: src_arm.q(), tgt_arm.arm_key: tgt_arm.q()}
        unwind_steps = max(
            15,
            *(
                int(np.ceil(np.abs(pickup_q.get(a.arm_key, q_starts[a.arm_key]) - q_starts[a.arm_key]).max() / 0.04))
                for a in (src_arm, tgt_arm)
            ),
        )
        mark("unwind", "unwind")
        for i in range(1, unwind_steps + 1):
            u = i / unwind_steps
            s_u = u**3 * (10 - 15 * u + 6 * u * u)
            cmd = {}
            for a in (src_arm, tgt_arm):
                q0 = q_starts[a.arm_key]
                q1 = pickup_q.get(a.arm_key, q0)
                q = plus_joint_step(q0 + (q1 - q0) * s_u, last.get(a.arm_key, q0))
                last[a.arm_key] = q
                cmd[a.arm_key] = q
                cmd[a.grip_key] = [0.0]
            step += 1
            yield cmd
    paths, names = [], []
    place_steps = ("over", "down", "open", "retreat", "back") if profiles else ("up", "over", "down", "open", "back")
    for label, arm, grip, hand, opening in (
        ("source_cup", src_arm, s_grip, s_hand, s_open),
        ("target_cup", tgt_arm, t_grip, t_hand, t_open),
    ):
        now = arm.grasp_point()
        if profiles:
            c_pos, c_rot = cup(label)
            c_up = c_rot.apply([0.0, 0.0, 1.0])
            arm_rot = arm.pose()[1]
            # Level minor in-hand pitch/roll while keeping fingers pitched >= 15 deg below horizontal so table-height
            # descent stays well inside the elbow / wrist soft limits (URDF reach probe: < 12 deg stalls above the desk)
            place_hand = Rotation.from_rotvec(np.cross(c_up, [0.0, 0.0, 1.0])) * arm_rot
            fwd = place_hand.apply([1.0, 0.0, 0.0])
            cur_pitch = float(np.degrees(np.arcsin(np.clip(-fwd[2], -1.0, 1.0))))
            min_pitch = min(pitches[label], 15.0)
            if cur_pitch < min_pitch:
                horiz = np.cross([0.0, 0.0, 1.0], fwd)
                horiz /= max(np.linalg.norm(horiz), 1e-9)
                place_hand = Rotation.from_rotvec(np.radians(min_pitch - cur_pitch) * horiz) * place_hand
            grip_offset = (place_hand * arm_rot.inv()).apply(now - c_pos)
            cup_down = start_pos[label] + [0.0, 0.0, PLACE_CLEAR]
            down = cup_down + grip_offset
            over = np.r_[down[:2], max(now[2], down[2] + C2C_RAISE)]
            rel_open = 1.0
            retreat_dir = np.r_[place_hand.apply([1.0, 0.0, 0.0])[:2], 0.0]
            retreat_dir /= max(np.linalg.norm(retreat_dir), 1e-9)
            retreat = down - (PLACE_BACK + 0.03) * retreat_dir
            keys = [
                (over, place_hand, 0, carry(now, over)),
                (down, place_hand, 0, carry(over, down) + 15),
                (down, place_hand, rel_open, PLUS_PLACE_OPEN),
                (retreat, place_hand, rel_open, carry(down, retreat)),
                (retreat + [0.0, 0.0, PLACE_BACK], place_hand, rel_open, 15),
            ]
        else:
            up = now + [0.0, 0.0, 0.0]
            over = np.r_[
                grip[:2], max(up[2], grip[2] + C2C_RAISE)
            ]  # back over its place at the carry height, then down
            down = grip + [0.0, 0.0, PLACE_CLEAR]
            back = down - hand.apply([PLACE_BACK, 0.0, 0.0]) + [0.0, 0.0, PLACE_BACK]
            keys = [
                (up, hand, 0, carry(now, up)),
                (over, hand, 0, carry(up, over)),
                (down, hand, 0, carry(over, down) + 10),
                (down, hand, opening, PLACE_OPEN),
                (back, hand, opening, carry(down, back)),
            ]
        paths.append(list(waypoints(now, arm.pose()[1], keys, bool(profiles))))
        names.append(named(keys, place_steps))
    for k, (s, t) in enumerate(itertools.zip_longest(*paths)):
        mark(names[0][k] if s else "parked", names[1][k] if t else "parked")
        yield act(s or paths[0][-1], t or paths[1][-1])


def plus_actions(env, place=True, phase=None):
    """g1d_pour_beans_plus: the cup-to-cup pour of all the beans between cups of any shape, by their layout "cavity"
    profiles and "grasp" entries; both cups put back on the desk (without `place`: the script ends with both held
    after the pour). `phase`: as cup_to_cup_actions'."""
    lm = env.scene_manager.layout_manager
    profiles, grips = {}, {}
    for label in ("source_cup", "target_cup"):
        cup = lm.get_scene_object(0, lm.get_instance_name(0, label))
        scale = float(np.asarray(getattr(cup, "scale", (1.0, 1.0, 1.0)), float).reshape(-1)[0])
        profiles[label] = (cup.instance_config["cavity"], scale)
        grips[label] = role_grip(cup.instance_config.get("grasp"), label.split("_")[0])
    return cup_to_cup_actions(env, pour_share=1.0, place=place, profiles=profiles, grips=grips, phase=phase)
