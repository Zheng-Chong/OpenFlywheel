"""scripts/datagen plugin for g1d_fold_towel (对折毛巾). The scripted expert is scripted_demo.DEMOS[TASK], through its
Limiter.

Acceptance towel_fold_v1, the task's check (scripts/objects/towel_fold.py) made tighter, held for HOLD frames in a
row: each near corner within CORNER_TOL of the far corner on its side, the far corners within FAR_TOL of where they
lay, folded to towel_fold.DEPTH of the width, at most towel_fold.CROSSING of the folded half below the other, both
grippers open at least OPEN.
"""

import numpy as np

from scripts.datagen.plugins.g1d_build_block_pattern import gripper_openness
from scripts.g1d import scripted_demo as demo
from scripts.objects import towel_fold

TASK = "g1d_fold_towel"
ACCEPTANCE = "towel_fold_v1"
STEP_LIM = 900  # actions: the task's
TAIL = 60  # actions the last command is held after the script ends
HOLD = 30  # frames (1 s) the acceptance must hold
OPEN = 0.8
CORNER_TOL, FAR_TOL = 0.03, 0.02  # m


def accepted(rest, now, openness):
    """Does the acceptance hold for the towel's nodes `now` (its own frame) and the grippers' openness?"""
    if min(openness) < OPEN:
        return False
    m = towel_fold.fold(rest, now)
    if max(m["corner_gap_m"]) >= CORNER_TOL or max(m["far_corner_moved_m"]) >= FAR_TOL:
        return False
    return towel_fold.DEPTH[0] < m["depth_ratio"] < towel_fold.DEPTH[1] and towel_fold.crossing(rest, now) <= (
        towel_fold.CROSSING
    )


class Episode:
    def __init__(self, env):
        self.env, self.lm = env, env.scene_manager.layout_manager
        self.parser = env.reward_manager.func_parser
        self.rest, _ = self.parser.towel_nodes(0, "towel")
        record = next(r for r in self.lm.get_layout_records(0, "Garment") if r.get("label") == "towel")
        self.meta = dict(
            towel=int(record["category_idx"]),
            pose=[float(v) for v in [*record["default_pos"], *record["default_ori"]]],
            nodes=len(self.rest),
        )
        self.reject = None
        self.last = None
        self.history = dict(towel_nodes=[], gripper_openness=[])

    def actions(self):
        limiter = demo.Limiter(self.env)
        return (limiter(action) for action in demo.DEMOS[TASK](self.env))

    def step(self):
        """After each action: record the towel's nodes (its own frame) and the grippers; True while it holds."""
        _, now = self.parser.towel_nodes(0, "towel")
        openness = gripper_openness(self.env)
        self.history["towel_nodes"].append(now.astype(np.float32))
        self.history["gripper_openness"].append(np.asarray(openness, dtype=np.float32))
        self.last = accepted(self.rest, now, openness)
        return self.last

    def privileged(self):
        """Per frame after its action: the towel's nodes (T, n, 3, its own frame: towel_fold.py), the flat start
        (n, 3) and gripper openness (T, 2)."""
        return {**{k: np.asarray(v) for k, v in self.history.items()}, "towel_rest": self.rest.astype(np.float32)}

    def summary(self):
        return dict(self.meta, final=bool(self.last))


def audit(privileged, quality):
    """Recompute the acceptance from the recorded nodes and grippers in each of the last HOLD frames. Raises
    AssertionError on a violation."""
    nodes, openness, rest = privileged["towel_nodes"], privileged["gripper_openness"], privileged["towel_rest"]
    assert nodes.shape == (quality["frames"], quality["nodes"], 3), nodes.shape
    assert len(openness) == quality["frames"]
    for frame in range(quality["frames"] - HOLD, quality["frames"]):
        assert accepted(rest.astype(float), nodes[frame].astype(float), openness[frame]), frame
    final = towel_fold.fold(rest.astype(float), nodes[-1].astype(float))
    return dict(task=TASK, frames_checked=HOLD, **final)
