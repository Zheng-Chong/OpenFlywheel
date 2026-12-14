"""57D wholebody atomic-skill experts for the 8 new P0 skills on `g1d_wuji_hand2_1_with_glove`.

Covers the 8 non-grasp / articulated / rotary P0 atomic skills complementing pick/place/insert/handover:
  - `push`      (palm_push)
  - `pull`      (hook_pull)
  - `open`      (hook_pull on articulated handle)
  - `close`     (palm_push on articulated door/drawer/lid)
  - `press`     (index_poke on button/key/pump)
  - `turn`      (pinch_twist on knob/cap/rotatable rigid)
  - `turn_on`   (index_poke or pinch_twist switch/knob OFF -> ON)
  - `turn_off`  (index_poke or pinch_twist switch/knob ON -> OFF)

Every generator:
  - Drives G1-D + `g1d_wuji_hand2_1_with_glove` through `_WujiWholeBodySession` + `WholeBodyLimiter`
    (zero motion violations, backward-compatible 54D upper-body prefix + waist/lift full-body control).
  - Never requires fingertip tactile sensors (`tactile_enabled=False`, `aux_supervision=["depth", "bbox_2d"]`).
  - Automatically emits validated frame-level `skill_segments` into `info_out`.
"""

from __future__ import annotations

from collections.abc import Generator, Sequence
from typing import Any

import numpy as np

from scripts.dexhands import (
    pour_beans_sharpa as pbs,
    x_anything_sharpa as xas,
    x_anything_wuji as xaw,
)
from scripts.g1d import wuji_primitives as wp, wuji_skill_vocab as vocab

AUX_SUPERVISION_DEFAULT: tuple[str, ...] = ("depth", "bbox_2d")


def _select_side(target_pt: Sequence[float], side: str | None) -> str:
    if side in ("left", "right"):
        return side
    return "left" if float(target_pt[0]) <= 0.0 else "right"


def _init_info(
    info_out: dict[str, Any] | None,
    skill: str,
    obj_name: str,
    *,
    primitive: str,
    side: str,
    target_name: str | None = None,
    relation: str | None = None,
) -> None:
    if info_out is None:
        return
    info_out.update(
        {
            "robot_model": vocab.ROBOT_MODEL_WUJI21_GLOVE,
            "tactile_enabled": False,
            "vocab_profile": vocab.VOCAB_PROFILE_EGO_V3,
            "aux_supervision": list(AUX_SUPERVISION_DEFAULT),
            "grasp_source": f"wuji_primitive:{primitive}",
            "grasp_type": primitive,
            "hand_side": side,
            "skill": vocab.normalize_skill(skill),
            "object_name": obj_name,
            "target_name": target_name,
            "relation": relation,
        }
    )


def _execute_primitive_waypoints(
    env: Any,
    waypoints: wp.PrimitiveWaypoints,
    *,
    skill: str,
    obj_name: str,
    target_name: str | None = None,
    relation: str | None = None,
    table_z: float = 0.72,
    info_out: dict[str, Any] | None = None,
    sess: xaw._WujiWholeBodySession | None = None,
    engage_steps: int = 16,
    action_steps: int = 34,
    hold_end_steps: int = 16,
) -> Generator[dict[str, Any], None, xaw._WujiWholeBodySession]:
    """Execute a `PrimitiveWaypoints` plan on `_WujiWholeBodySession` and record frame-level `skill_segments`."""
    robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
    reaches = [np.zeros(3, dtype=np.float64) for _ in robots]
    sess = xaw._reuse_or_create_session(env, reaches, sess)
    idx = sess.by_side[waypoints.side]
    arm = sess.arms[idx]

    _init_info(
        info_out,
        skill,
        obj_name,
        primitive=waypoints.primitive,
        side=waypoints.side,
        target_name=target_name,
        relation=relation,
    )

    frame_counter = 0

    def _yield_counted(gen):
        nonlocal frame_counter
        for act in gen:
            frame_counter += 1
            yield act

    waist_grasp, lift_grasp = xas.compute_wholebody_grasp_pose(table_z, waypoints.contact_pos[:2], sess.waist0)
    yield from _yield_counted(xaw._preposition_torso(sess, waist_grasp, lift_grasp))

    seg_start = frame_counter
    q_app = wp.clip_safe_wuji_qpos(waypoints.approach_qpos, side=waypoints.side, limits=arm.hand_limits)
    q_act = wp.clip_safe_wuji_qpos(waypoints.action_qpos, side=waypoints.side, limits=arm.hand_limits)
    q_open = wp.clip_safe_wuji_qpos(xaw.OPEN_POSE, side=waypoints.side, limits=arm.hand_limits)
    end_rot = waypoints.action_end_rot if waypoints.action_end_rot is not None else waypoints.mount_rot

    # 1. Hover -> approach -> contact in approach_qpos
    yield from _yield_counted(sess.move_arm(idx, waypoints.hover_pos, waypoints.mount_rot, hand_q=q_app, steps=45))
    yield from _yield_counted(sess.move_arm(idx, waypoints.approach_pos, waypoints.mount_rot, hand_q=q_app, steps=22))
    yield from _yield_counted(sess.move_arm(idx, waypoints.contact_pos, waypoints.mount_rot, hand_q=q_app, steps=20))

    # 2. Engage hand posture if action_qpos differs from approach_qpos (e.g. hook_pull / pinch_twist)
    if float(np.max(np.abs(q_act - q_app))) > 1e-3:
        for h_t in pbs.interp_hand(q_app, q_act, engage_steps):
            yield from _yield_counted(sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True}))

    # 3. Execute primitive stroke (poke / push / pull / twist)
    yield from _yield_counted(
        sess.move_arm(idx, waypoints.action_end_pos, end_rot, hand_q=q_act, steps=action_steps, loaded=True)
    )
    yield from _yield_counted(sess.hold_steps(hold_end_steps, loaded={arm.arm_key: True}))

    # 4. Disengage hand back to compact q_app BEFORE retreating clear, then relax to open
    if float(np.max(np.abs(q_act - q_app))) > 1e-3:
        for h_t in pbs.interp_hand(q_act, q_app, 14):
            yield from _yield_counted(sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: False}))
    yield from _yield_counted(sess.move_arm(idx, waypoints.retreat_pos, end_rot, hand_q=q_app, steps=26, loaded=False))
    for h_t in pbs.interp_hand(q_app, q_open, 12):
        yield from _yield_counted(sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: False}))
    yield from _yield_counted(sess.hold_steps(10, loaded={arm.arm_key: False}))

    seg_end = max(seg_start, frame_counter - 1)
    if info_out is not None:
        segs = list(info_out.get("skill_segments") or [])
        segs.append(
            vocab.build_skill_segment(
                len(segs),
                skill,
                obj_name,
                start_frame=seg_start,
                end_frame=seg_end,
                active_hand=waypoints.side,
                primitive=waypoints.primitive,
                target=target_name,
                relation=relation,
            )
        )
        info_out["skill_segments"] = segs
    return sess


def _resolve_session_limits(
    env: Any,
    target_pt: Sequence[float],
    side: str | None,
    sess: xaw._WujiWholeBodySession | None,
) -> tuple[xaw._WujiWholeBodySession, str, np.ndarray | None]:
    """Create or reuse `_WujiWholeBodySession` and return `(sess, side, arm.hand_limits)`."""
    s = _select_side(target_pt, side)
    robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
    reaches = [np.zeros(3, dtype=np.float64) for _ in robots]
    sess = xaw._reuse_or_create_session(env, reaches, sess)
    arm = sess.arms[sess.by_side[s]]
    return sess, s, getattr(arm, "hand_limits", None)


def _offset_along_dir(point: Sequence[float], direction: Sequence[float], dist_m: float) -> np.ndarray:
    pt = np.asarray(point, dtype=np.float64).reshape(3)
    if abs(float(dist_m)) <= 1e-9:
        return pt
    d = np.asarray(direction, dtype=np.float64).reshape(3)
    dn = float(np.linalg.norm(d))
    return pt + (d / dn) * float(dist_m) if dn > 1e-6 else pt


def wuji_press_actions(
    env: Any,
    target_point: Sequence[float],
    *,
    obj_name: str = "button",
    surface_normal: Sequence[float] = (0.0, 0.0, 1.0),
    stroke_depth_m: float = 0.018,
    side: str | None = None,
    table_z: float = 0.72,
    info_out: dict[str, Any] | None = None,
    sess: xaw._WujiWholeBodySession | None = None,
):
    """Execute P0 `press` via `index_poke`."""
    sess, s, limits = _resolve_session_limits(env, target_point, side, sess)
    wps = wp.plan_index_poke_waypoints(
        target_point, surface_normal, side=s, stroke_depth_m=stroke_depth_m, limits=limits
    )
    return (
        yield from _execute_primitive_waypoints(
            env, wps, skill="press", obj_name=obj_name, table_z=table_z, info_out=info_out, sess=sess, action_steps=18
        )
    )


def wuji_push_actions(
    env: Any,
    contact_point: Sequence[float],
    push_dir: Sequence[float],
    *,
    obj_name: str = "object",
    push_dist_m: float = 0.14,
    side: str | None = None,
    table_z: float = 0.72,
    info_out: dict[str, Any] | None = None,
    sess: xaw._WujiWholeBodySession | None = None,
):
    """Execute P0 `push` via `palm_push`."""
    sess, s, limits = _resolve_session_limits(env, contact_point, side, sess)
    wps = wp.plan_palm_push_waypoints(contact_point, push_dir, side=s, push_dist_m=push_dist_m, limits=limits)
    return (
        yield from _execute_primitive_waypoints(
            env, wps, skill="push", obj_name=obj_name, table_z=table_z, info_out=info_out, sess=sess
        )
    )


def wuji_pull_actions(
    env: Any,
    handle_point: Sequence[float],
    pull_dir: Sequence[float],
    *,
    obj_name: str = "object",
    pull_dist_m: float = 0.14,
    side: str | None = None,
    table_z: float = 0.72,
    info_out: dict[str, Any] | None = None,
    sess: xaw._WujiWholeBodySession | None = None,
):
    """Execute P0 `pull` via `hook_pull`."""
    sess, s, limits = _resolve_session_limits(env, handle_point, side, sess)
    wps = wp.plan_hook_pull_waypoints(handle_point, pull_dir, side=s, pull_dist_m=pull_dist_m, limits=limits)
    return (
        yield from _execute_primitive_waypoints(
            env, wps, skill="pull", obj_name=obj_name, table_z=table_z, info_out=info_out, sess=sess
        )
    )


def wuji_open_actions(
    env: Any,
    handle_point: Sequence[float],
    pull_dir: Sequence[float],
    *,
    obj_name: str = "drawer",
    open_dist_m: float = 0.14,
    standoff_m: float = 0.0,
    side: str | None = None,
    table_z: float = 0.72,
    info_out: dict[str, Any] | None = None,
    sess: xaw._WujiWholeBodySession | None = None,
):
    """Execute P0 `open` on articulated handle via `hook_pull`."""
    pt = _offset_along_dir(handle_point, pull_dir, standoff_m)
    sess, s, limits = _resolve_session_limits(env, pt, side, sess)
    wps = wp.plan_hook_pull_waypoints(pt, pull_dir, side=s, pull_dist_m=open_dist_m, limits=limits)
    return (
        yield from _execute_primitive_waypoints(
            env, wps, skill="open", obj_name=obj_name, table_z=table_z, info_out=info_out, sess=sess
        )
    )


def wuji_close_actions(
    env: Any,
    contact_point: Sequence[float],
    push_dir: Sequence[float],
    *,
    obj_name: str = "drawer",
    close_dist_m: float = 0.14,
    standoff_m: float = 0.0,
    side: str | None = None,
    table_z: float = 0.72,
    info_out: dict[str, Any] | None = None,
    sess: xaw._WujiWholeBodySession | None = None,
):
    """Execute P0 `close` on articulated door/drawer/lid via `palm_push`."""
    pt = _offset_along_dir(contact_point, push_dir, -float(standoff_m))
    sess, s, limits = _resolve_session_limits(env, pt, side, sess)
    wps = wp.plan_palm_push_waypoints(pt, push_dir, side=s, push_dist_m=close_dist_m, limits=limits)
    return (
        yield from _execute_primitive_waypoints(
            env, wps, skill="close", obj_name=obj_name, table_z=table_z, info_out=info_out, sess=sess
        )
    )


def wuji_turn_actions(
    env: Any,
    knob_center: Sequence[float],
    *,
    obj_name: str = "knob",
    rot_axis: Sequence[float] = (0.0, 0.0, 1.0),
    angle_rad: float = float(np.deg2rad(90.0)),
    diameter_m: float = 0.035,
    side: str | None = None,
    table_z: float = 0.72,
    info_out: dict[str, Any] | None = None,
    sess: xaw._WujiWholeBodySession | None = None,
):
    """Execute P0 `turn` via `pinch_twist`."""
    sess, s, limits = _resolve_session_limits(env, knob_center, side, sess)
    wps = wp.plan_pinch_twist_waypoints(
        knob_center, rot_axis, angle_rad=angle_rad, diameter_m=diameter_m, side=s, limits=limits
    )
    return (
        yield from _execute_primitive_waypoints(
            env, wps, skill="turn", obj_name=obj_name, table_z=table_z, info_out=info_out, sess=sess
        )
    )


def wuji_turn_on_actions(
    env: Any,
    target_point: Sequence[float],
    *,
    obj_name: str = "switch",
    mode: str = "poke",
    axis_or_normal: Sequence[float] = (0.0, 0.0, 1.0),
    angle_rad: float = float(np.deg2rad(75.0)),
    diameter_m: float = 0.032,
    side: str | None = None,
    table_z: float = 0.72,
    info_out: dict[str, Any] | None = None,
    sess: xaw._WujiWholeBodySession | None = None,
):
    """Execute P0 `turn_on` via `index_poke` (button/toggle) or `pinch_twist` (rotary dial/faucet)."""
    sess, s, limits = _resolve_session_limits(env, target_point, side, sess)
    if mode == "twist":
        wps = wp.plan_pinch_twist_waypoints(
            target_point, axis_or_normal, angle_rad=angle_rad, diameter_m=diameter_m, side=s, limits=limits
        )
    else:
        wps = wp.plan_index_poke_waypoints(target_point, axis_or_normal, side=s, limits=limits)
    return (
        yield from _execute_primitive_waypoints(
            env, wps, skill="turn_on", obj_name=obj_name, table_z=table_z, info_out=info_out, sess=sess
        )
    )


def wuji_turn_off_actions(
    env: Any,
    target_point: Sequence[float],
    *,
    obj_name: str = "switch",
    mode: str = "poke",
    axis_or_normal: Sequence[float] = (0.0, 0.0, 1.0),
    angle_rad: float = float(np.deg2rad(-75.0)),
    diameter_m: float = 0.032,
    side: str | None = None,
    table_z: float = 0.72,
    info_out: dict[str, Any] | None = None,
    sess: xaw._WujiWholeBodySession | None = None,
):
    """Execute P0 `turn_off` via `index_poke` (button/toggle) or `pinch_twist` (rotary dial/faucet)."""
    sess, s, limits = _resolve_session_limits(env, target_point, side, sess)
    if mode == "twist":
        wps = wp.plan_pinch_twist_waypoints(
            target_point, axis_or_normal, angle_rad=angle_rad, diameter_m=diameter_m, side=s, limits=limits
        )
    else:
        wps = wp.plan_index_poke_waypoints(target_point, axis_or_normal, side=s, limits=limits)
    return (
        yield from _execute_primitive_waypoints(
            env, wps, skill="turn_off", obj_name=obj_name, table_z=table_z, info_out=info_out, sess=sess
        )
    )
