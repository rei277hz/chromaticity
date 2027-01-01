"""The rounded JMh search needs no private charts or fit jobs."""
import json
from math import log2
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import jmh_grid as grid, ok_model, ok_place


class Screen:
    def __init__(self, layout, expansion=0):
        self.layout = np.asarray(layout)
        self.expansion = expansion
        self.adjusted = set()

    def scores(self, layouts):
        if not all(grid.legal(v, self.expansion) for v in layouts):
            raise AssertionError("Invalid proposal reached the training screen")
        return 1. + np.sum(((layouts - self.layout) / np.maximum(self.layout, 1.))**2, axis=1)

    def adjust(self, layout):
        if tuple(layout) in self.adjusted:
            raise AssertionError("Duplicate adjustment")
        self.adjusted.add(tuple(layout))
        return self.scores([layout])[0]


class GridTests(unittest.TestCase):
    def setUp(self):
        self.layout = list(ok_model.design("jmh").layout)
        self.layout[9:13] = [.075, .325, .525, .7]

    def test_physical_units_and_special_anchors(self):
        self.assertEqual(sorted(i for _, block in grid.GROUPS for i in block), list(grid.ACTIVE))
        self.assertEqual([grid.step(8, level) for level in range(3)], [.05, .01, .005])
        self.assertEqual([grid.step(7, level) for level in range(3)], [5., 5., 2.5])
        self.assertEqual([grid.step(9, level) for level in range(3)], [.05, .025, .0125])
        self.assertEqual([grid.step(0, level) for level in range(3)], [.5, .25, .125])
        direct = grid._direct(grid._point(self.layout), 1)
        for i in grid.EV:
            point = grid._move(direct, (i,), (grid.GREY,))
            record = grid._record(point, 1)
            self.assertEqual(set(record["special"]), {ok_place.NAMES[j] for j in (*grid.FIXED, i)})
            self.assertEqual(record["grid"][ok_place.NAMES[i]], log2(.18))
            nits = ok_model.nits(np.array(record["layout"]), "jmh")
            self.assertAlmostEqual(float(nits[i]), .18 * 203.)
            for j in grid.FIXED:
                self.assertAlmostEqual(float(nits[j]), 1000.)
            self.assertEqual(grid._point(record["layout"]), point)
        self.assertTrue(grid.legal(self.layout))
        for i in grid.FIXED:
            moved = self.layout.copy()
            moved[i] += .01
            self.assertFalse(grid.legal(moved))
        with self.assertRaisesRegex(ValueError, "Raw saturation pivot"):
            grid._record(grid._move(direct, (8,), (.356,)), 2)

    def test_grouped_search_and_refinement(self):
        studies = [grid.search(self.layout, level, Screen(self.layout)) for level in (0, 1)]
        studies = json.loads(json.dumps(studies, sort_keys=True, allow_nan=False))
        for s in studies:
            self.assertEqual(len(s["history"]), 2 * len(grid.GROUPS))
            self.assertTrue(all(r["adjusted"] <= 8 for r in s["history"]))
            self.assertTrue(any(c["direct"] for c in s["candidates"]))
            self.assertTrue(all(grid.legal(c["layout"]) for c in s["candidates"]))
        picks = grid.choose(studies)
        self.assertEqual(len({tuple(r["layout"]) for r in picks}), 6)
        self.assertTrue(any(len(r["special"]) > 3 for r in picks))
        for i, r in enumerate(picks):
            if r["label"] == "Wider ramps":
                self.assertLess(r["curvature"], min(p["curvature"] for p in picks[:i]))
        for r in picks:
            self.assertEqual(set(r["grid"]), set(ok_place.NAMES))
            self.assertFalse(r["refined"])
            ok_model.design("jmh", r["layout"])
        local = [grid.search(r["layout"], 2, Screen(r["layout"])) for r in picks[:2]]
        refined = grid.choose(local)
        self.assertEqual(len({tuple(r["layout"]) for r in refined}), 6)
        self.assertTrue(all(r["refined"] for r in refined))
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            grid.choose([studies[0], local[0]])
        studies[0]["candidates"][0]["grid"][ok_place.NAMES[8]] = 100.
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            grid.choose(studies)

    def test_interior_repairs_and_expansion(self):
        source = self.layout.copy()
        source[3:6] = ok_model.neutral(np.array([10., 10.2, 10.4]), "jmh").tolist()
        source[7:13] = [1., .02, .60, .65, .70, .80]
        self.assertFalse(grid.legal(source))
        for level in range(3):
            study = grid.search(source, level, Screen(source))
            self.assertFalse(study["direct_legal"])
            nearest, = (c for c in study["candidates"] if c["nearest"])
            v = nearest["layout"]
            self.assertTrue(grid.legal(v))
            self.assertTrue(np.all(np.diff(v[3:6]) > .1))
            self.assertTrue(np.all(np.diff([*v[9:13], 1.]) > np.array([.05, .05, .1, .1]) + 1.e-9))
        self.layout[8] = 1.28
        self.assertFalse(grid.legal(self.layout))
        self.assertTrue(grid.legal(self.layout, 1))
        study = grid.search(self.layout, 1, Screen(self.layout, 1), expansion=1)
        self.assertEqual(grid.choose([study], 1)[0]["layout"][8], 1.28)

    def test_one_tick_fallbacks_and_fixed_peaks(self):
        self.layout[1] = float(ok_model.neutral(.18 * 203., "jmh"))
        self.layout[7] = 55.
        self.layout[9:13] = [.1, .2, .5, .7]
        probes = {(i, sign): v for i, sign, v in grid.one_tick(self.layout)}
        self.assertEqual(set(probes), {(i, sign) for i in grid.ACTIVE for sign in (-1, 1)})
        for (i, sign), v in probes.items():
            self.assertTrue(grid.legal(v))
            self.assertEqual(np.flatnonzero(np.array(v) != self.layout).tolist(), [i])
            self.assertGreater(sign * (v[i] - self.layout[i]), 0.)
        self.assertEqual(probes[9, 1][9], .125)
        self.assertEqual(probes[8, 1][8], .37)
        self.assertEqual(grid._point(probes[1, -1])[1], -2.5)
        self.assertEqual(grid._point(probes[1, 1])[1], -2.)
        self.layout[12] = .9
        with self.assertRaisesRegex(ValueError, "interior"):
            list(grid.one_tick(self.layout))

    def test_nonfinite_screen_fails_closed(self):
        screen = Screen(self.layout)
        screen.adjust = lambda _: float("nan")
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            grid.search(self.layout, 0, screen)

    def test_warm_black_lift_constrains_nearest_and_tick_fallback(self):
        self.layout[7] = 51.
        run = grid.search(self.layout, 1, Screen(self.layout), minimum_black=50.5)
        self.assertFalse(run["direct_legal"])
        self.assertTrue(all(c["layout"][7] >= 50.5 for c in run["candidates"]))
        nearest, = (c["layout"] for c in run["candidates"] if c["nearest"])
        self.assertEqual(nearest[7], 55.)
        moves = {(i, s): v for i, s, v in grid.one_tick(nearest, minimum_black=50.5)}
        self.assertEqual(moves[7, -1][7], 52.5)
