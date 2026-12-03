"""Scripted experts for the new G1-D non-prehensile and Tier-3 transitional block tasks:
    - g1d_push_block_to_zone       (closed-loop segmented planar push with closed-finger blade)
    - g1d_build_block_tower        (3-4 layer sequential vertical stack on live measured tops)
    - g1d_copy_block_row_by_card   (card-guided 1D left-to-right row placement)
    - g1d_assemble_block_arch      (two-pillar + measured-midpoint spanning lintel placement)

Kept in its own module (without touching scripts/g1d/scripted_demo.py) so existing registered
expert versions in scripts/datagen/experts.json remain completely drift-free.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.g1d import scripted_demo as demo
from scripts.objects import block_intermediate as bi, block_patterns

PUSH_HOVER = 0.08  # m above tabletop during approach/reposition
PUSH_BACKOFF = 0.028  # m behind block surface along -push_dir before contact (keeps reach comfortable)
PUSH_BLADE_HALF = 0.010  # m half-thickness of closed Dex1-1 fingertips along push_dir
PUSH_STEP_M = 0.035  # m max advance per closed-loop push segment
PUSH_MAX_SEGMENTS = 12
PUSH_STOP_DIST = 0.012  # m from zone center: stop pushing
PUSH_FOLLOW_THROUGH = 0.004  # m compliance compensation under high block-table friction (L3 mu up to 1.05)
PUSH_LATERAL_REALIGN = 0.014  # m off-line error triggering lift-and-realign
PUSH_CLOSE_CMD = 0.0  # fully closed Dex1-1 fingers act as a flat vertical pusher blade


def _push_hand_rot(arm_key: str, push_dir: np.ndarray) -> Rotation:
    """Orient closed Dex1-1 fingertips perpendicular to `push_dir` using the arm's reachable half-turn
    (left arm near -pi/2, right arm near +pi/2 so wrist never twists 180 deg into singularity)."""
    prefer = demo.PATTERN_PLACE_YAW[arm_key]
    base = float(np.arctan2(push_dir[1], push_dir[0])) + np.pi / 2.0
    yaw = min((base, base + np.pi), key=lambda a: abs(demo.wrap(a - prefer)))
    return Rotation.from_euler("z", yaw) * demo.TOP_ROT


def _half_extent_along(rot: Rotation, ext: np.ndarray, u: np.ndarray) -> float:
    """Half-extent of an oriented box with extents `ext` projected onto planar unit vector `u`."""
    r2 = rot.as_matrix()[:2, :2]
    return 0.5 * (abs(float(u @ r2[:, 0])) * float(ext[0]) + abs(float(u @ r2[:, 1])) * float(ext[1]))


def push_block_to_zone_actions(env):
    """g1d_push_block_to_zone: closed-loop segmented planar push of `target_block` into `zone` without lifting."""
    robot = demo.Robot(env)
    robot.settle = demo.PATTERN_SETTLE
    zone_xy = demo.as_np(robot.lm.get_instance_pose(0, label="zone")[0])[:2]
    b_pos, _, b_ext, b_bot, b_top = robot.object("target_block")
    table = float(b_bot)
    b_h = max(0.010, float(b_top - b_bot))
    # Explicit fingertip Z: clear the tabletop by >= TABLE_CLEAR while striking low (<= 8 mm) to prevent tipping
    # even on high-friction L3 cylinders/cubes (mu up to 1.05).
    tip_z = table + max(demo.TABLE_CLEAR, min(0.28 * b_h, 0.008))
    push_z = tip_z + demo.FINGER_TIPS
    hover_z = table + PUSH_HOVER

    arm = robot.arm_for(float(b_pos[0]))
    engaged = False
    last_dir = None

    for seg in range(PUSH_MAX_SEGMENTS):
        cur_full, cur_rot, cur_ext, _, _ = robot.object("target_block")
        cur_pos = cur_full[:2]
        delta = zone_xy - cur_pos
        dist = float(np.linalg.norm(delta))
        if dist <= PUSH_STOP_DIST:
            break
        u = delta / dist
        hand = _push_hand_rot(arm.arm_key, u)
        half_along = _half_extent_along(cur_rot, cur_ext, u)

        need_realign = not engaged
        if engaged and last_dir is not None:
            # Check heading drift / lateral offset
            cos_sim = float(np.clip(np.dot(u, last_dir), -1.0, 1.0))
            if cos_sim < 0.94 or dist * float(np.sqrt(max(0.0, 1.0 - cos_sim * cos_sim))) > PUSH_LATERAL_REALIGN:
                need_realign = True

        if need_realign:
            behind_xy = cur_pos - u * (half_along + PUSH_BLADE_HALF + PUSH_BACKOFF)
            if engaged:
                cur_pt = arm.grasp_point()
                yield from robot.move(arm, [(np.r_[cur_pt[:2], hover_z], hand, PUSH_CLOSE_CMD, 20)])
            yield from robot.move(
                arm,
                [
                    (np.r_[behind_xy, hover_z], hand, PUSH_CLOSE_CMD, 36),
                    (np.r_[behind_xy, push_z], hand, PUSH_CLOSE_CMD, 24),
                ],
            )
            engaged = True

        step = min(PUSH_STEP_M, dist)
        # Blade front edge sits at `push_xy + u * PUSH_BLADE_HALF`, pushing block center forward by `step`
        # (+ small compliance follow-through so high-friction IK lag still lands cleanly inside the 25 mm zone).
        advance = step + min(PUSH_FOLLOW_THROUGH, max(0.0, dist - step + PUSH_FOLLOW_THROUGH))
        push_xy = cur_pos + u * (advance - half_along - PUSH_BLADE_HALF)
        n_steps = max(20, int(np.ceil(advance / 0.0010)))
        print(f"[block_intermediate_demo] push seg {seg}: dist={dist * 1000:.1f} mm, step={step * 1000:.1f} mm")
        yield from robot.move(arm, [(np.r_[push_xy, push_z], hand, PUSH_CLOSE_CMD, n_steps)])
        last_dir = u

    # Retract cleanly straight up so the pusher never snags or lifts the block
    cur_pt, cur_rot = arm.grasp_point(), arm.pose()[1]
    yield from robot.move(arm, [(np.r_[cur_pt[:2], hover_z], cur_rot, PUSH_CLOSE_CMD, 24)])
    yield from demo.atomic_done(robot, arm, table)


def build_block_tower_actions(env):
    """g1d_build_block_tower: stack `block_0..block_{n-1}` vertically at TOWER_XY on live measured tops."""
    robot = demo.Robot(env)
    robot.settle = demo.PATTERN_SETTLE
    labels = env.tower_labels(0)
    table = min(float(robot.object(label)[3]) for label in labels)
    site = np.asarray(bi.TOWER_XY, dtype=float)

    for i, label in enumerate(labels):
        grasp = yield from demo.atomic_pick(robot, label)
        if i == 0:
            target_xy = site
            surface = table
        else:
            below = robot.object(labels[i - 1])
            target_xy = below[0][:2]
            surface = float(below[4])
        print(f"[block_intermediate_demo] tower layer {i} ({label}) -> {target_xy.round(3)} on z={surface:.3f}")
        yield from demo.place_turned(robot, grasp, target_xy, surface, label)
        following = labels[i + 1] if i + 1 < len(labels) else None
        if following is None or robot.arm_for(robot.object(following)[0][0]) is not grasp[0]:
            x, y, up = demo.PATTERN_ASIDE
            side = np.sign(robot.home[grasp[0].arm_key][0][0])
            robot.send_aside(grasp[0], np.array([side * x, y, table + up]), demo.PATTERN_ASIDE_ACTIONS)
    yield from robot.finish()


def copy_block_row_by_card_actions(env):
    """g1d_copy_block_row_by_card: line up `block_0..block_{n-1}` into left-to-right slots matching the card."""
    robot = demo.Robot(env)
    robot.settle = demo.PATTERN_SETTLE
    pat = env.pattern_of(0)
    labels = bi.row_labels(pat)
    table = min(float(robot.object(label)[3]) for label in labels)
    slots = bi.row_slots(len(labels))

    order = sorted(robot.arms, key=lambda a: robot.home[a.arm_key][0][0])
    plan = sorted(enumerate(labels), key=lambda p: order.index(robot.arm_for(robot.object(p[1])[0][0])))
    for n, (i, label) in enumerate(plan):
        grasp = yield from demo.atomic_pick(robot, label)
        yield from demo.place_turned(robot, grasp, np.asarray(slots[i], dtype=float), table, label)
        following = plan[n + 1][1] if n + 1 < len(plan) else None
        if following is None or robot.arm_for(robot.object(following)[0][0]) is not grasp[0]:
            x, y, up = demo.PATTERN_ASIDE
            side = np.sign(robot.home[grasp[0].arm_key][0][0])
            robot.send_aside(grasp[0], np.array([side * x, y, table + up]), demo.PATTERN_ASIDE_ACTIONS)
    yield from robot.finish()


def assemble_block_arch_actions(env):
    """g1d_assemble_block_arch: place `pillar_left` and `pillar_right` spaced by `arch_span`, then place `lintel`
    onto the live measured midpoint aligned with the actual pillar-to-pillar axis."""
    robot = demo.Robot(env)
    robot.settle = demo.PATTERN_SETTLE
    l_entry = demo.layout_entry(env, "lintel")
    l_cat = l_entry["category"]
    l_scale = l_entry.get("scale")
    l_scale_x = float(l_scale[0]) if l_scale is not None else 1.0
    span = bi.arch_span(l_cat, scale=l_scale_x)
    site = np.asarray(bi.ARCH_XY, dtype=float)
    table = min(float(robot.object(k)[3]) for k in ("pillar_left", "pillar_right", "lintel"))

    pillar_plan = [
        ("pillar_left", site + np.array([-span / 2.0, 0.0])),
        ("pillar_right", site + np.array([span / 2.0, 0.0])),
    ]
    for idx, (label, target_xy) in enumerate(pillar_plan):
        grasp = yield from demo.atomic_pick(robot, label)
        yield from demo.place_turned(robot, grasp, target_xy, table, label)
        nxt = pillar_plan[idx + 1][0] if idx + 1 < len(pillar_plan) else "lintel"
        if robot.arm_for(robot.object(nxt)[0][0]) is not grasp[0]:
            x, y, up = demo.PATTERN_ASIDE
            side = np.sign(robot.home[grasp[0].arm_key][0][0])
            robot.send_aside(grasp[0], np.array([side * x, y, table + up]), demo.PATTERN_ASIDE_ACTIONS)

    # Measure actual landed pillars to center & orient lintel accurately
    lp_obj = robot.object("pillar_left")
    rp_obj = robot.object("pillar_right")
    mid_xy = 0.5 * (lp_obj[0][:2] + rp_obj[0][:2])
    top_z = max(float(lp_obj[4]), float(rp_obj[4]))
    axis_rad = float(np.arctan2(rp_obj[0][1] - lp_obj[0][1], rp_obj[0][0] - lp_obj[0][0]))

    grasp = yield from demo.atomic_pick(robot, "lintel")
    arm, hand, offset, grip_height, _open_cmd, close_cmd = grasp
    yaw = (hand * demo.TOP_ROT.inv()).as_euler("zyx")[0]
    period = np.radians(min(block_patterns.YAW_PERIOD[l_cat], 180))
    in_hand = (
        demo.yaw_of(robot.object("lintel")[1].as_matrix()) - (arm.pose()[1] * demo.TOP_ROT.inv()).as_euler("zyx")[0]
    )
    # Align lintel local X along axis_rad (mod pi)
    final = demo.PATTERN_PLACE_YAW[arm.arm_key] + axis_rad
    if period:
        off = (final + in_hand - axis_rad + period / 2.0) % period - period / 2.0
        final -= off
    turn = demo.wrap(final - yaw)
    carry = max(48, int(np.ceil(abs(turn) / demo.PATTERN_TURN_RATE)))
    held = Rotation.from_euler("z", turn) * hand
    yield from robot.place(
        arm, held, offset, grip_height, demo.TURNED_RELEASE, close_cmd, mid_xy, top_z, carry=carry, label="lintel"
    )
    yield from demo.atomic_done(robot, arm, table)


DEMOS = {
    "g1d_push_block_to_zone": push_block_to_zone_actions,
    "g1d_build_block_tower": build_block_tower_actions,
    "g1d_copy_block_row_by_card": copy_block_row_by_card_actions,
    "g1d_assemble_block_arch": assemble_block_arch_actions,
}
