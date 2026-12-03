"""19D fixed-base wholebody (`g1d_wb19`: waist pitch + lift + dual-arm gripper) X-Anything scripted experts.

Covers `g1d_pick_anything`, `g1d_place_anything`, `g1d_put_anything_in`, `g1d_handover_anything`, and
`g1d_sort_anything` on top of `AffordanceGraspRobot` + v4.1 / v4.4 / v4.3 arm experts without modifying
`scripted_demo.py` or any registered 16D expert module.

Each episode adapts the robot's lift column and waist pitch to the layout's table height and farthest target/receptacle
depth *before* constructing `PickRobotWB` / `PlaceRobotWB` / `PutRobotWB` / `SortRobotWB` / `HandoverRobot` (so
`Reach()` and home poses reflect the post-adaptation shoulder frame), then runs the arm expert while holding the adapted
body posture inside every action. When object `affordance.json` sidecars are available (via `BZF_AFFORDANCE_DIR`,
`affordance_map`, or asset directory), `AffordanceGraspRobot` plans verified local grasps first (supporting wider
68-150 mm objects via handles, rims, and necks) and automatically falls back to BBox heuristics otherwise.
"""

from collections.abc import Mapping
from functools import partial

import numpy as np

from scripts.g1d import (
    affordance_grasp,
    handover_v43,
    place_v42,
    place_v43,
    place_v44,
    scripted_demo as demo,
    sort_anything_demo,
    sort_v43,
    wholebody_demo as wb,
)
from scripts.objects import place_anything, sort_anything

WB_MAX_PITCH = float(np.deg2rad(22.0))  # rad: safe active-vision + table-clearance pitch for X-Anything
WB_COMFORT_REACH_Y = 0.32  # m from base_y=-0.73 before allocating waist pitch


class PickRobotWB(wb.WholebodyMixin, place_v44.StallBreakMixin, affordance_grasp.AffordanceGraspRobot):
    """19D wholebody pick expert: AffordanceGraspRobot (with GraspRobot41 BBox fallback) + stall-break settle."""

    affordance_part_tags = affordance_grasp.TASK_PART_POLICIES["pick"]["part_tags"]
    affordance_exclude_tags = affordance_grasp.TASK_PART_POLICIES["pick"]["exclude_tags"]
    affordance_prefer_tags = affordance_grasp.TASK_PART_POLICIES["pick"]["prefer_tags"]
    affordance_max_approach_z = affordance_grasp.TASK_PART_POLICIES["pick"]["max_approach_z"]
    affordance_side_max_approach_z = 0.15


class _AffordanceRoutePlaceBase(place_v44.StallBreakMixin, affordance_grasp.AffordanceGraspRobot):
    """AffordanceGraspRobot + place_v42 `ik_within` + place_v43 whole-route replay + stall-break settle."""

    placing = False
    slender_deep = False
    affordance_side_max_approach_z = 0.15

    def __init__(self, env, *args, **kwargs):
        super().__init__(env, *args, **kwargs)
        self.spot = place_v43.Spot(self)
        self.routing = False
        env.place_route = []

    def _command(self, arm, point, rot, grip):
        if not self.placing:
            return super()._command(arm, point, rot, grip)
        self.hold[arm.arm_key] = place_v42.ik_within(arm, point, rot)
        self.grip[arm.grip_key] = [float(grip)]
        self._advance(arm.arm_key)
        if self.step % 20 == 0:
            err = np.linalg.norm(arm.grasp_point() - point)
            print(f"[x_anything_wb] {self.step:3d} {arm.arm_key} err {err:.3f}")
        self.step += 1
        return dict(self.hold) | self.grip

    def pick(self, label, *args, **kwargs):
        self.routing = label == "target"
        return (yield from super().pick(label, *args, **kwargs))

    def order(self, cands):
        first = ["deep", "v3"] if self.slender_deep else ["v3"]
        return sorted(cands, key=lambda c: first.index(c[4]) if c[4] in first else len(first))

    def _route_label(self):
        return "target"

    def route(self, cand, lift):
        """(m off grip, m off over spot, m off set-down) replayed on the URDF (handles angled affordance pre-grasp)."""
        a, hand, grip, _, name = cand
        centre, x_rot, _, bottom, _ = self.object(self._route_label())
        r = place_v43.Route(self.reach[a.arm_key])
        if affordance_grasp._is_affordance_name(name):
            hover, pre_grasp, lift_pos, is_side = affordance_grasp.compute_pre_grasp_waypoints(
                grip, hand, lift, table_z=float(bottom)
            )
        else:
            lift_pos = grip + np.array([0.0, 0.0, float(lift)], dtype=float)
            hover, pre_grasp, is_side = lift_pos, lift_pos, False
        q, _ = r.move(a.q(), [(hover, hand, 0.0, 54)], place_v43.ARM_IK_MARGIN)
        if is_side:
            q, _ = r.move(q, [(pre_grasp, hand, 0.0, max(16, self.DESCEND // 2))], place_v43.ARM_IK_MARGIN)
        q, off_grip = r.move(q, [(grip, hand, 0.0, self.DESCEND)], place_v43.ARM_IK_MARGIN)
        if off_grip > place_v43.ROUTE_TOL:
            return off_grip, 1.0, 1.0
        q, _ = r.move(q, [(lift_pos, hand, 0.0, 30)], place_v43.ARM_IK_MARGIN)
        offset = hand.inv().apply(centre - grip)
        point, above = self.spot.set_down(self.spot.xy(x_rot), hand, offset, grip[2] - bottom, bottom + lift)
        carry = max(48, int(np.ceil(np.linalg.norm(above - lift_pos) / demo.PLACE_SPEED * 30)))
        q, off_above = r.move(q, [(above, hand, 0.0, carry)], place_v42.PLACE_JOINT_MARGIN)
        _, off_point = r.move(q, [(point, hand, 0.0, 30)], place_v42.PLACE_JOINT_MARGIN)
        return off_grip, off_above, off_point

    def _can_route(self, cand):
        reach = self.reach.get(cand[0].arm_key) if isinstance(self.reach, dict) else None
        return self.spot is not None and reach is not None and hasattr(reach, "fk") and hasattr(reach, "lim")

    def choose(self, cands, lift):
        if not self.routing:
            return super().choose(cands, lift)
        self.routing = False
        aff_cands = [c for c in cands if affordance_grasp._is_affordance_name(c[4])]
        non_aff = [c for c in cands if not affordance_grasp._is_affordance_name(c[4])]
        planner = getattr(self, "planner", None)
        max_bbox_w = planner.spec.max_width if planner is not None else 0.070
        graspable_non_aff = [c for c in non_aff if float(c[3]) <= max_bbox_w]

        # 1. Prefer an affordance grasp whose full pick + carry + set-down route reaches the receptacle.
        for cand in aff_cands:
            if not self._can_route(cand):
                continue
            off = self.route(cand, lift)
            ok = off[0] <= place_v43.ROUTE_TOL and off[2] <= place_v43.ROUTE_TOL
            self.env.place_route.append(dict(grasp=cand[4], off_mm=[round(v * 1000) for v in off], ok=ok))
            print(f"[x_anything_wb] route of {cand[4]}: off grip / over spot / set-down {np.round(off, 3)} m")
            if ok:
                return cand, None

        # 2. For narrow objects that physically fit the jaw (<= max_width), try PlaceRobot43 whole-route BBox
        #    selection before settling for an affordance whose set-down route fell short.
        for cand in self.order(graspable_non_aff):
            if not self._can_route(cand):
                continue
            off = self.route(cand, lift)
            ok = off[0] <= place_v43.ROUTE_TOL and off[2] <= place_v43.ROUTE_TOL
            self.env.place_route.append(dict(grasp=cand[4], off_mm=[round(v * 1000) for v in off], ok=ok))
            print(f"[scripted_demo] route of {cand[4]}: off grip / over the spot / set-down {np.round(off, 3)} m")
            if ok:
                return cand, None

        # 3. For wide objects (68-150 mm, where graspable_non_aff is empty) or when no full route reaches set-down,
        #    prefer a URDF grasp-reachable affordance candidate over BBox fallback.
        for cand in aff_cands:
            m = self.miss(cand, lift)
            if m[0] <= demo.GRASP_TOL[0] and m[1] <= demo.GRASP_TOL[1]:
                return cand, m

        print("[scripted_demo] no grasp's route reaches the set-down: fallback")
        return super().choose(graspable_non_aff or aff_cands or cands, lift)


class PlaceRobotWB(wb.WholebodyMixin, _AffordanceRoutePlaceBase):
    """19D wholebody place expert: part_tag-aware affordance grasp + route replay + place v4.4."""

    affordance_part_tags = affordance_grasp.TASK_PART_POLICIES["place"]["part_tags"]
    affordance_exclude_tags = affordance_grasp.TASK_PART_POLICIES["place"]["exclude_tags"]
    affordance_prefer_tags = affordance_grasp.TASK_PART_POLICIES["place"]["prefer_tags"]
    affordance_max_approach_z = affordance_grasp.TASK_PART_POLICIES["place"]["max_approach_z"]


class PutRobotWB(wb.WholebodyMixin, _AffordanceRoutePlaceBase):
    """19D wholebody put-in expert: part_tag-aware affordance grasp + route replay + put v4.4."""

    slender_deep = True
    affordance_part_tags = affordance_grasp.TASK_PART_POLICIES["put"]["part_tags"]
    affordance_exclude_tags = affordance_grasp.TASK_PART_POLICIES["put"]["exclude_tags"]
    affordance_prefer_tags = affordance_grasp.TASK_PART_POLICIES["put"]["prefer_tags"]
    affordance_max_approach_z = affordance_grasp.TASK_PART_POLICIES["put"]["max_approach_z"]


class _AffordanceSortBase(_AffordanceRoutePlaceBase):
    """Multi-item affordance sort expert combining AffordanceGraspRobot with SortRobot43's SlotSpot routing."""

    def __init__(self, env, *args, **kwargs):
        affordance_grasp.AffordanceGraspRobot.__init__(self, env, *args, **kwargs)
        self.spot, self.item, self.routing = None, None, False
        env.place_route, env.place_log = [], []

    def _route_label(self):
        return self.item

    def aim(self, item, receptacle, geom, start):
        self.item = item
        self.spot = sort_v43.SlotSpot(self, item, receptacle, geom, start)
        is_container = geom["kind"] == "container"
        self.slender_deep = is_container
        policy = affordance_grasp.TASK_PART_POLICIES["put" if is_container else "place"]
        self.affordance_part_tags = policy["part_tags"]
        self.affordance_exclude_tags = policy["exclude_tags"]
        self.affordance_prefer_tags = policy["prefer_tags"]

    def pick(self, label, *args, **kwargs):
        self.routing = label == self.item
        n = len(self.env.place_route)
        out = yield from affordance_grasp.AffordanceGraspRobot.pick(self, label, *args, **kwargs)
        for r in self.env.place_route[n:]:
            r["item"] = label
        return out


class SortRobotWB(wb.WholebodyMixin, _AffordanceSortBase):
    """19D wholebody sort expert: AffordanceGraspRobot + SortRobot44 + WholebodyMixin."""


def _target_pose(env, label):
    lm = env.scene_manager.layout_manager
    pos, _ = lm.get_instance_pose(0, label=label)
    return demo.as_np(pos)


def pick_anything_wb_actions(env):
    """19D wholebody expert for g1d_pick_anything (body adaptation + affordance grasp / v4.1 fallback + stall-break)."""
    target_pos = _target_pose(env, "target")
    table_top_z = wb.table_top_z_from_env(env, fallback_z=float(target_pos[2]) - 0.03)
    body = yield from wb.adapt_body_to_scene(
        env,
        target_y=float(target_pos[1]),
        target_z=float(target_pos[2]),
        table_top_z=table_top_z,
        max_pitch=WB_MAX_PITCH,
        comfort_reach_y=WB_COMFORT_REACH_Y,
    )
    yield from demo.pick_anything_v4_actions(env, partial(PickRobotWB, body=body))


def _place_or_put_wb_actions(env, robot_class):
    target_pos = _target_pose(env, "target")
    rec_pos = _target_pose(env, place_anything.LABEL)
    reach_y = max(float(target_pos[1]), float(rec_pos[1]))
    reach_z = min(float(target_pos[2]), float(rec_pos[2]))
    table_top_z = wb.table_top_z_from_env(env, fallback_z=reach_z - 0.03)
    body = yield from wb.adapt_body_to_scene(
        env,
        target_y=reach_y,
        target_z=reach_z,
        table_top_z=table_top_z,
        max_pitch=WB_MAX_PITCH,
        comfort_reach_y=WB_COMFORT_REACH_Y,
    )
    yield from place_v42.place_anything_actions(env, partial(robot_class, body=body))


def place_anything_wb_actions(env):
    """19D wholebody expert for g1d_place_anything (body adaptation + affordance grasp + place v4.4)."""
    yield from _place_or_put_wb_actions(env, PlaceRobotWB)


def put_anything_in_wb_actions(env):
    """19D wholebody expert for g1d_put_anything_in (body adaptation + affordance grasp + put v4.4)."""
    yield from _place_or_put_wb_actions(env, PutRobotWB)


def handover_anything_wb_actions(env):
    """19D wholebody expert for g1d_handover_anything (body adaptation + handover v4.3)."""
    target_pos = _target_pose(env, "target")
    rec_pos = _target_pose(env, place_anything.LABEL)
    reach_y = max(float(target_pos[1]), float(rec_pos[1]))
    reach_z = min(float(target_pos[2]), float(rec_pos[2]))
    table_top_z = wb.table_top_z_from_env(env, fallback_z=reach_z - 0.03)
    body = yield from wb.adapt_body_to_scene(
        env,
        target_y=reach_y,
        target_z=reach_z,
        table_top_z=table_top_z,
        max_pitch=WB_MAX_PITCH,
        comfort_reach_y=WB_COMFORT_REACH_Y,
    )
    for cmd in handover_v43.handover_anything_actions(env):
        yield (dict(cmd) | body) if body else cmd


def sort_anything_wb_actions(env):
    """19D wholebody expert for g1d_sort_anything (body adaptation + affordance grasp + sort v4.4)."""
    lm = env.scene_manager.layout_manager
    saved = (getattr(lm, "saved_layouts", None) or [None])[0] or {}
    rigid = saved.get("Rigid") or {}
    labels = [
        e["label"]
        for es in rigid.values()
        for e in (es or ())
        if isinstance(e, Mapping)
        and isinstance(e.get("label"), str)
        and (e["label"].startswith(sort_anything.ITEM) or e["label"].startswith(sort_anything.RECEPTACLE))
    ]
    poses = [_target_pose(env, lbl) for lbl in labels] if labels else [np.array([0.0, -0.40, 0.78])]
    reach_y = max(float(p[1]) for p in poses)
    reach_z = min(float(p[2]) for p in poses)
    table_top_z = wb.table_top_z_from_env(env, fallback_z=reach_z - 0.03)
    body = yield from wb.adapt_body_to_scene(
        env,
        target_y=reach_y,
        target_z=reach_z,
        table_top_z=table_top_z,
        max_pitch=WB_MAX_PITCH,
        comfort_reach_y=WB_COMFORT_REACH_Y,
    )
    yield from sort_anything_demo.sort_anything_actions(env, partial(SortRobotWB, body=body), carry=sort_v43.carry)
