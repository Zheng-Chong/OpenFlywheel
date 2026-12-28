import random
import unittest

import numpy as np

from scripts.objects import towel_fold, towel_wipe
from scripts.objects.test_towel_fold import grid


class TowelWipeTest(unittest.TestCase):
    def test_folded_start_is_a_pad_of_four_layers(self):
        rest = grid(0.30, 0.30)
        folded = towel_wipe.folded_points(rest)
        gap = towel_wipe.FOLD_GAP
        for axis in (0, 1):  # 0 .. 0.15, the creases bulging out a few mm
            self.assertGreater(folded[:, axis].min(), -towel_wipe.LAYERS * gap)
            self.assertAlmostEqual(folded[:, axis].max(), towel_wipe.FOLDED[axis])
        flat = (np.abs(rest[:, 0]) > 1e-9) & (np.abs(rest[:, 1]) > 1e-9)  # off both fold lines
        np.testing.assert_allclose(sorted(set(np.round(folded[flat, 2] / gap, 6))), range(towel_wipe.LAYERS))
        corner = np.all(np.isclose(rest[:, :2], [-0.15, -0.15]), axis=1)  # the near left corner, turned over twice
        np.testing.assert_allclose(folded[corner], [[0.15, 0.15, 2 * gap]])
        d = np.linalg.norm(folded[:, None] - folded[None], axis=-1) + np.eye(len(folded))
        self.assertGreaterEqual(d.min(), gap - 1e-9)  # no two nodes closer than a layer (the creases' layers apart)
        rest_d = np.linalg.norm(rest[:, None] - rest[None], axis=-1)
        edges = np.isclose(rest_d, rest_d[rest_d > 0].min())  # grid neighbours
        self.assertLess((d[edges] / rest_d[edges]).max(), 1.2)  # no edge starts stretched much: it would spring open

    def test_the_sauce_is_an_irregular_puddle_in_its_box(self):
        box = towel_wipe.cells((0.0, -0.45))
        for seed in range(20):
            mask = towel_wipe.stain_mask(seed)
            self.assertTrue(0.25 < mask.mean() < 0.75, (seed, mask.mean()))
            sauce = towel_wipe.cells((0.0, -0.45), seed=seed)
            self.assertTrue(10 <= len(sauce) < len(box), (seed, len(sauce)))
            self.assertTrue(all(any(np.allclose(c, b) for b in box) for c in sauce))
            np.testing.assert_array_equal(sauce, towel_wipe.cells((0.0, -0.45), seed=seed))
            rgba = towel_wipe.stain_rgba(seed)
            self.assertEqual(rgba.shape, (*mask.shape, 4))
            np.testing.assert_array_equal(rgba[::-1, :, 3] > 0, mask)
        self.assertFalse(np.array_equal(towel_wipe.stain_mask(0), towel_wipe.stain_mask(1)))

    def test_only_a_moving_towel_on_the_table_wipes(self):
        cells = towel_wipe.cells((0.0, -0.45))
        self.assertEqual(len(cells), round(towel_wipe.STAIN_SIZE[0] / 0.02) * round(towel_wipe.STAIN_SIZE[1] / 0.02))
        table = 0.75
        towel = np.c_[cells, np.full(len(cells), table + 0.0015)]  # a node lying on each cell's centre
        still = towel_wipe.wiped_now(cells, towel, towel, table)
        self.assertFalse(still.any())
        moved = towel_wipe.wiped_now(cells, towel - [0.002, 0.0, 0.0], towel, table)
        self.assertTrue(moved.all())
        lifted = towel_wipe.wiped_now(cells, towel - [0.002, 0.0, 0.0], towel + [0.0, 0.0, 0.01], table)
        self.assertFalse(lifted.any())
        ok, m = towel_wipe.done(moved, towel, table)
        self.assertTrue(ok, m)
        self.assertFalse(towel_wipe.done(moved, towel + [0.0, 0.0, 0.05], table)[0])  # still held up
        heap = towel.copy()
        heap[:5, 2] += 0.04  # wiped into a heap, a few nodes 4 cm up: let go of all the same
        self.assertTrue(towel_wipe.done(moved, heap, table)[0])

    def test_layouts_stay_in_their_ranges(self):
        rng = random.Random(0)
        for _ in range(50):
            xy, yaw, stain, _ = towel_wipe.layout(rng)
            pos, quat = towel_wipe.towel_pose((0.0, 0.0), yaw)
            centre = towel_fold.to_world(
                [[*np.array(towel_wipe.FOLDED) / 2, 0.0]], [*xy, 0.0], towel_fold.yaw_quat(yaw)
            )
            for value, (lo, hi) in zip(centre[0][:2], towel_wipe.TOWEL_CENTRE):
                self.assertTrue(lo - 1e-9 <= value <= hi + 1e-9)
            for value, (lo, hi) in zip(stain, towel_wipe.STAIN_CENTRE):
                self.assertTrue(lo <= value <= hi)
            towel_left = centre[0][0] - towel_wipe.FOLDED[0] / 2
            self.assertGreater(towel_left - 0.02, stain[0] + towel_wipe.STAIN_SIZE[0] / 2)  # the towel beside it


if __name__ == "__main__":
    unittest.main()
