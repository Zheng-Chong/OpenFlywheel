import random
import unittest

import numpy as np

from scripts.objects import towel_fold


def grid(length, width, spacing=0.01):
    x, y = np.meshgrid(np.linspace(-length / 2, length / 2, round(length / spacing) + 1),
                       np.linspace(-width / 2, width / 2, round(width / spacing) + 1))  # fmt: skip
    return np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]


def folded(rest, gap=0.002):
    """The near half laid over onto the far half, `gap` above it."""
    now = rest.copy()
    near = rest[:, 1] < 0
    now[near, 1] = -rest[near, 1]
    now[near, 2] = gap
    return now


class TowelFoldTest(unittest.TestCase):
    def test_a_fold_onto_the_far_edge_passes_and_a_flat_towel_fails(self):
        for length, width in towel_fold.TOWELS.values():
            rest = grid(length, width)
            ok, m = towel_fold.folded(rest, folded(rest))
            self.assertTrue(ok, m)
            self.assertLess(max(m["corner_gap_m"]), 1e-9)
            self.assertAlmostEqual(m["depth_ratio"], 0.5, places=6)
            self.assertFalse(towel_fold.folded(rest, rest.copy())[0])

    def test_failures(self):
        rest = grid(0.30, 0.30)
        short = folded(rest)
        short[rest[:, 1] < 0, 1] -= 0.05  # laid 5 cm short of the far edge
        through = folded(rest, gap=-0.002)  # the folded half below the other
        dragged = folded(rest)
        dragged[:, 1] += 0.04  # the whole towel pulled 4 cm away: far corners moved
        for now in (short, through, dragged):
            self.assertFalse(towel_fold.folded(rest, now)[0])

    def test_frames_and_corners(self):
        rest = grid(0.70, 0.30)
        pos, quat = [0.02, -0.41, 0.716], towel_fold.yaw_quat(5.0)
        world = towel_fold.to_world(rest, pos, quat)
        np.testing.assert_allclose(towel_fold.to_local(world, pos, quat), rest, atol=1e-12)
        c = towel_fold.corners(rest)
        np.testing.assert_allclose(rest[c["near_left"], :2], [-0.35, -0.15])
        np.testing.assert_allclose(rest[c["far_right"], :2], [0.35, 0.15])

    def test_layout_pose_stays_in_its_ranges(self):
        rng = random.Random(0)
        for index, (_, width) in towel_fold.TOWELS.items():
            for _ in range(50):
                (x, y), yaw = towel_fold.layout_pose(index, rng)
                self.assertLessEqual(abs(x), towel_fold.CENTRE_X[index])
                self.assertLessEqual(abs(y - width / 2 - towel_fold.NEAR_EDGE_Y), towel_fold.EDGE_Y + 1e-12)
                self.assertLessEqual(abs(yaw), towel_fold.YAW)


if __name__ == "__main__":
    unittest.main()
