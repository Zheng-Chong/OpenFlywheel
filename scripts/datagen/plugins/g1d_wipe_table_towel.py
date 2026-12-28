"""scripts/datagen plugin for g1d_wipe_table_towel (用毛巾擦桌子). The scripted expert is scripted_demo.DEMOS[TASK],
through its Limiter.

Acceptance towel_wipe_v1, the task's check (scripts/objects/towel_wipe.py) made tighter, held for HOLD frames in a
row: at least WIPED of the stain's cells wiped, the towel lying on the table, both grippers open at least OPEN. The
audit recomputes the wiped cells from the recorded nodes, frame by frame, as the task does.
"""

import numpy as np

from scripts.datagen.plugins.g1d_build_block_pattern import gripper_openness
from scripts.g1d import scripted_demo as demo
from scripts.objects import towel_wipe

TASK = "g1d_wipe_table_towel"
ACCEPTANCE = "towel_wipe_v1"
STEP_LIM = 900  # actions: the task's
TAIL = 60  # actions the last command is held after the script ends
HOLD = 30  # frames (1 s) the acceptance must hold
OPEN = 0.8
WIPED = 0.95


def accepted(wiped, nodes, table_z, openness):
    ok, m = towel_wipe.done(wiped, nodes, table_z)
    return min(openness) >= OPEN and ok and m["wiped"] >= WIPED


class Episode:
    def __init__(self, env):
        self.env = env
        stain = env.scene_manager.config["env0"]["Task"]["stain"]
        self.meta = dict(stain=dict(stain), table_z=float(env.table_z(0)))
        self.reject = None
        self.last = None
        self.history = dict(towel_nodes=[], towel_held=[], gripper_openness=[])

    def actions(self):
        limiter = demo.Limiter(self.env)
        return (limiter(action) for action in demo.DEMOS[TASK](self.env))

    def step(self):
        """After each action: record the towel's nodes (env frame), whether a hand holds it, the grippers; True while
        the acceptance holds."""
        env = self.env
        nodes = env.grasp.nodes(0).cpu().numpy().astype(float) - env.scene_manager.env_origins[0].cpu().numpy()
        openness = gripper_openness(env)
        self.history["towel_nodes"].append(nodes.astype(np.float32))
        self.history["towel_held"].append(bool(any(env.grasp.held_nodes(0))))
        self.history["gripper_openness"].append(np.asarray(openness, dtype=np.float32))
        self.last = accepted(env.stain[0]["wiped"], nodes, self.meta["table_z"], openness)
        return self.last

    def privileged(self):
        """Per frame after its action: the towel's nodes (T, n, 3, env frame), whether a hand held it (T,), gripper
        openness (T, 2)."""
        return {k: np.asarray(v) for k, v in self.history.items()}

    def summary(self):
        return dict(self.meta, wiped=float(np.mean(self.env.stain[0]["wiped"])), final=bool(self.last))


def audit(privileged, quality):
    """Recompute the wiped cells from the recorded nodes and the acceptance in each of the last HOLD frames. Raises
    AssertionError on a violation."""
    nodes, held, openness = privileged["towel_nodes"], privileged["towel_held"], privileged["gripper_openness"]
    frames = quality["frames"]
    assert len(nodes) == len(held) == len(openness) == frames, (len(nodes), len(held), len(openness), frames)
    stain, table_z = quality["stain"], quality["table_z"]
    cells = towel_wipe.cells(stain["centre"], stain["size"], stain["cell"], stain.get("seed"))
    wiped = np.zeros(len(cells), dtype=bool)
    for frame in range(frames):
        if frame and held[frame]:
            wiped |= towel_wipe.wiped_now(cells, nodes[frame - 1].astype(float), nodes[frame].astype(float), table_z,
                                          stain["cell"])  # fmt: skip
        if frame >= frames - HOLD:
            assert accepted(wiped, nodes[frame].astype(float), table_z, openness[frame]), frame
    return dict(task=TASK, frames_checked=HOLD, wiped=float(np.mean(wiped)))
