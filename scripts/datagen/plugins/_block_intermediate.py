"""Shared collection plugin for the 4 new G1-D block tasks (`scripts/objects/block_intermediate.py`):
    - g1d_push_block_to_zone       (strict zero-lift < 15 mm, within 25 mm of zone, settled, distractors undisturbed)
    - g1d_build_block_tower        (layers upright & stacked within 10 mm xy / 6 mm z, distractors still, open)
    - g1d_copy_block_row_by_card   (blocks in left-to-right row matching card groups, distractors undisturbed, open)
    - g1d_assemble_block_arch      (two pillars + spanning lintel upright & aligned, distractors undisturbed, open)

Also computes continuous monotonic milestone progress `progress(...) in [0.0, 1.0]` per frame so
dual-loop RSI receives smooth gradient signal even on hard G2/G3 layouts with 0% strict SR.
"""

from __future__ import annotations

import numpy as np

from env.reward_manager import block_checks
from scripts.datagen.plugins.g1d_build_block_pattern import gripper_openness
from scripts.g1d import block_intermediate_demo as idemo, scripted_demo as demo
from scripts.objects import block_intermediate as bi, block_patterns

ACCEPTANCE = "block_intermediate_v1"
TAIL = 60
HOLD = 30
OPEN = 0.8
FPS = 30.0
STAY = 0.025
STACK_XY, STACK_Z = 0.010, 0.006
ROW_GAP, ROW_Y = (0.035, 0.065), 0.010
ARCH_XY, ARCH_Z, ARCH_YAW = 0.012, 0.006, 10.0
TILT = 6.0
SETTLED_MPS = 0.015


def as_dict(labels, poses):
    return {
        k: (np.asarray(p[:3], float), demo.from_wxyz(np.asarray(p[3:], float)).as_matrix())
        for k, p in zip(labels, poses)
    }


def _near(poses, start, label, tol=STAY):
    return float(np.linalg.norm(poses[label][0][:2] - np.asarray(start[label], float)[:2])) < tol


def _settled(poses, prev_poses, labels, max_speed=SETTLED_MPS):
    if prev_poses is None:
        return True
    for k in labels:
        speed = float(np.linalg.norm(poses[k][0][:3] - prev_poses[k][0][:3])) * FPS
        if speed >= max_speed:
            return False
    return True


def accepted(task, poses, openness, meta, *, max_lift=0.0, prev_poses=None):
    """Strict collection acceptance check for one frame."""
    size, table, start = meta["sizes"], meta["table_z"], meta["start"]
    hands = min(openness) >= OPEN

    if task == "g1d_push_block_to_zone":
        pos, rot = poses["target_block"]
        cur_lift = block_checks.lift_height(pos, size["target_block"], table)
        if max(max_lift, cur_lift) >= bi.PUSH_MAX_LIFT:
            return False
        in_zone = block_checks.placed_on(
            pos, rot, size["target_block"], poses["zone"][0], table, bi.PUSH_STRICT_RADIUS, TILT
        )
        others = [b for b in meta["blocks"] if b != "target_block"]
        ok_others = all(_near(poses, start, b, STAY) for b in others)
        return bool(in_zone and ok_others and _settled(poses, prev_poses, ["target_block"]))

    if task == "g1d_build_block_tower":
        tower = meta["tower_labels"]
        base_pos, base_rot = poses[tower[0]]
        base_ok = block_checks.placed_on(base_pos, base_rot, size[tower[0]], base_pos, table, 0.01, TILT)
        stacked = all(
            block_checks.stacked_on(
                poses[top][0], poses[top][1], size[top], poses[bot][0], size[bot], STACK_XY, STACK_Z, TILT
            )
            for bot, top in zip(tower[:-1], tower[1:])
        )
        others = [b for b in meta["blocks"] if b not in tower]
        ok_others = all(_near(poses, start, b, STAY) for b in others)
        return bool(hands and base_ok and stacked and ok_others)

    if task == "g1d_copy_block_row_by_card":
        labels = meta["row_labels"]
        groups = meta.get("row_groups")
        row_ok = block_checks.in_row_grouped(
            [poses[b][0] for b in labels],
            [poses[b][1] for b in labels],
            groups,
            ROW_GAP,
            ROW_Y,
            TILT,
        )
        others = [b for b in meta["blocks"] if b not in labels]
        ok_others = all(_near(poses, start, b, STAY) for b in others)
        return bool(hands and row_ok and ok_others)

    if task == "g1d_assemble_block_arch":
        l_cat = meta["categories"]["lintel"]
        l_scale_x = float(size["lintel"][0]) / float(block_patterns.SIZES[l_cat][0])
        span_range = bi.arch_span_range(l_cat, scale=l_scale_x)
        arch_ok = block_checks.arch_assembled(
            poses["pillar_left"][0],
            poses["pillar_left"][1],
            size["pillar_left"],
            poses["pillar_right"][0],
            poses["pillar_right"][1],
            size["pillar_right"],
            poses["lintel"][0],
            poses["lintel"][1],
            size["lintel"],
            table,
            span_range=span_range,
            xy_tol=ARCH_XY,
            z_tol=ARCH_Z,
            tilt=TILT,
            yaw_tol=ARCH_YAW,
        )
        required = {"pillar_left", "pillar_right", "lintel"}
        others = [b for b in meta["blocks"] if b not in required]
        ok_others = all(_near(poses, start, b, STAY) for b in others)
        return bool(hands and arch_ok and ok_others)

    raise ValueError(f"Unknown intermediate block task: {task}")


def progress(task, poses, openness, meta, *, max_lift=0.0):
    """Continuous milestone progress score in [0.0, 1.0] for dual-loop RSI diagnostics."""
    size, table, start = meta["sizes"], meta["table_z"], meta["start"]
    hands = 1.0 if min(openness) >= OPEN else 0.0

    if task == "g1d_push_block_to_zone":
        pos, rot = poses["target_block"]
        cur_lift = block_checks.lift_height(pos, size["target_block"], table)
        if max(max_lift, cur_lift) >= bi.PUSH_MAX_LIFT:
            return 0.0  # anti-cheating penalty: lifting zeroes milestone credit
        zone_xy = poses["zone"][0][:2]
        start_xy = np.asarray(start["target_block"], float)[:2]
        d0 = max(1e-3, float(np.linalg.norm(zone_xy - start_xy)))
        d = float(np.linalg.norm(zone_xy - pos[:2]))
        moved = float(np.linalg.norm(pos[:2] - start_xy))
        frac = float(np.clip(1.0 - d / d0, 0.0, 1.0))
        in_zone = block_checks.placed_on(
            pos, rot, size["target_block"], poses["zone"][0], table, bi.PUSH_STRICT_RADIUS, TILT
        )
        if in_zone:
            return 1.0
        contact_bonus = 0.10 if moved > 0.008 else 0.0
        return round(min(0.90, contact_bonus + 0.80 * frac), 4)

    if task == "g1d_build_block_tower":
        tower = meta["tower_labels"]
        n_pairs = max(1, len(tower) - 1)
        base_pos, base_rot = poses[tower[0]]
        moved_base = float(np.linalg.norm(base_pos[:2] - np.asarray(start[tower[0]], float)[:2])) > 0.02
        base_ok = block_checks.placed_on(base_pos, base_rot, size[tower[0]], base_pos, table, 0.01, TILT)
        score = 0.15 if (base_ok and moved_base) else 0.0
        stacked_cnt = 0
        for bot, top in zip(tower[:-1], tower[1:]):
            if block_checks.stacked_on(
                poses[top][0],
                poses[top][1],
                size[top],
                poses[bot][0],
                size[bot],
                STACK_XY * 1.5,
                STACK_Z * 1.5,
                TILT * 1.5,
            ):
                stacked_cnt += 1
            else:
                break
        score += 0.75 * (stacked_cnt / n_pairs)
        if stacked_cnt == n_pairs and base_ok and hands:
            score = 1.0
        return round(min(1.0, score), 4)

    if task == "g1d_copy_block_row_by_card":
        labels = meta["row_labels"]
        groups = meta.get("row_groups")
        if block_checks.in_row_grouped(
            [poses[b][0] for b in labels], [poses[b][1] for b in labels], groups, ROW_GAP, ROW_Y, TILT
        ):
            return 1.0 if hands else 0.90
        slots = bi.row_slots(len(labels))
        hits = sum(
            1
            for b, sxy in zip(labels, slots)
            if float(np.linalg.norm(poses[b][0][:2] - np.asarray(sxy, float))) < 0.030
            and block_checks.tilt_deg(poses[b][1]) < TILT * 1.5
        )
        return round(min(0.85, 0.85 * hits / max(1, len(labels))), 4)

    if task == "g1d_assemble_block_arch":
        l_cat = meta["categories"]["lintel"]
        l_scale_x = float(size["lintel"][0]) / float(block_patterns.SIZES[l_cat][0])
        span_range = bi.arch_span_range(l_cat, scale=l_scale_x)
        if block_checks.arch_assembled(
            poses["pillar_left"][0],
            poses["pillar_left"][1],
            size["pillar_left"],
            poses["pillar_right"][0],
            poses["pillar_right"][1],
            size["pillar_right"],
            poses["lintel"][0],
            poses["lintel"][1],
            size["lintel"],
            table,
            span_range=span_range,
            xy_tol=ARCH_XY,
            z_tol=ARCH_Z,
            tilt=TILT,
            yaw_tol=ARCH_YAW,
        ):
            return 1.0 if hands else 0.90
        lp, lr = poses["pillar_left"]
        rp, rr = poses["pillar_right"]
        span = float(np.linalg.norm(rp[:2] - lp[:2]))
        l_ok = block_checks.placed_on(lp, lr, size["pillar_left"], lp, table, 0.01, TILT * 1.5)
        r_ok = block_checks.placed_on(rp, rr, size["pillar_right"], rp, table, 0.01, TILT * 1.5)
        moved_l = float(np.linalg.norm(lp[:2] - np.asarray(start["pillar_left"], float)[:2])) > 0.02
        moved_r = float(np.linalg.norm(rp[:2] - np.asarray(start["pillar_right"], float)[:2])) > 0.02
        score = (0.25 if (l_ok and moved_l) else 0.0) + (0.25 if (r_ok and moved_r) else 0.0)
        if l_ok and r_ok and span_range[0] < span < span_range[1]:
            score = max(score, 0.60)
        return round(min(0.85, score), 4)

    raise ValueError(f"Unknown intermediate block task: {task}")


class Episode:
    def __init__(self, env):
        self.env, self.lm, self.task = env, env.scene_manager.layout_manager, env.task_name
        entries = env.entries(0)
        self.labels = sorted(entries)
        blocks = env.blocks(0)
        self.meta = dict(
            labels=self.labels,
            blocks=blocks,
            categories={k: entries[k]["category"] for k in self.labels},
            paints={k: entries[k]["category_idx"] for k in blocks},
            sizes={k: [float(v) for v in env.size(0, k)] for k in blocks},
            table_z=float(env.table_z(0)),
            start={k: [float(v) for v in xy] for k, xy in env.start[0].items()},
        )
        if self.task == "g1d_build_block_tower":
            self.meta["tower_labels"] = env.tower_labels(0)
        elif self.task == "g1d_copy_block_row_by_card":
            pat = env.pattern_of(0)
            self.meta["row_pattern"] = pat["name"]
            self.meta["row_labels"] = bi.row_labels(pat)
            self.meta["row_groups"] = bi.row_groups(pat)
        self.reject = None
        self.last = False
        self.max_lift = 0.0
        self.max_progress = 0.0
        self.last_progress = 0.0
        self._prev_poses = None
        self.history = dict(object_poses=[], gripper_openness=[], progress=[])

    def poses(self):
        return np.array(
            [np.concatenate([demo.as_np(v) for v in self.lm.get_instance_pose(0, label=k)]) for k in self.labels]
        )

    def actions(self):
        limiter = demo.Limiter(self.env)
        return (limiter(action) for action in idemo.DEMOS[self.task](self.env))

    def step(self):
        poses, openness = self.poses(), gripper_openness(self.env)
        pdict = as_dict(self.labels, poses)
        if self.task == "g1d_push_block_to_zone":
            cur_lift = block_checks.lift_height(
                pdict["target_block"][0], self.meta["sizes"]["target_block"], self.meta["table_z"]
            )
            self.max_lift = max(self.max_lift, cur_lift)
        prog = progress(self.task, pdict, openness, self.meta, max_lift=self.max_lift)
        self.last_progress = prog
        self.max_progress = max(self.max_progress, prog)
        self.history["object_poses"].append(poses.astype(np.float32))
        self.history["gripper_openness"].append(np.asarray(openness, dtype=np.float32))
        self.history["progress"].append(np.float32(prog))
        self.last = accepted(self.task, pdict, openness, self.meta, max_lift=self.max_lift, prev_poses=self._prev_poses)
        self._prev_poses = pdict
        return self.last

    def privileged(self):
        return {k: np.asarray(v) for k, v in self.history.items()}

    def summary(self):
        out = dict(
            self.meta,
            final=bool(self.last),
            final_progress=float(self.last_progress),
            max_progress=float(self.max_progress),
        )
        if self.task == "g1d_push_block_to_zone":
            out["max_lift_m"] = float(self.max_lift)
        return out


def audit(privileged, quality):
    """Recompute strict acceptance across the last HOLD frames (plus full-trajectory zero-lift for push)."""
    poses, openness = privileged["object_poses"], privileged["gripper_openness"]
    assert poses.shape == (quality["frames"], len(quality["labels"]), 7), poses.shape
    assert len(openness) == quality["frames"]
    max_lift = 0.0
    if quality["task"] == "g1d_push_block_to_zone":
        idx = quality["labels"].index("target_block")
        size = quality["sizes"]["target_block"]
        tz = quality["table_z"]
        for f in range(quality["frames"]):
            max_lift = max(max_lift, block_checks.lift_height(poses[f, idx, :3], size, tz))
        assert max_lift < bi.PUSH_MAX_LIFT, ("push_lifted", max_lift)
    prev = None
    for frame in range(quality["frames"] - HOLD, quality["frames"]):
        pdict = as_dict(quality["labels"], poses[frame])
        ok = accepted(quality["task"], pdict, openness[frame], quality, max_lift=max_lift, prev_poses=prev)
        assert ok, (quality["task"], frame)
        prev = pdict
    res = dict(task=quality["task"], frames_checked=HOLD)
    if quality["task"] == "g1d_push_block_to_zone":
        res["max_lift_m"] = float(max_lift)
    return res
