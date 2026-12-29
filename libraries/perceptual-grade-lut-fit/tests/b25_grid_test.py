"""B25 photographic grid, feasibility repairs, training search and refinement."""
from dataclasses import replace
import json
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import b09_layout, b25_grid as grid, b25_layout as layout
from color_tools.perceptual_grade_lut_fit import b25_model, control_landmarks, control_toning


class Screen:
    def __init__(self, d):
        self.domain = layout.Domain(d)
        self.adjustments = set()

    def score(self, v):
        if not self.domain.valid(v):
            raise ValueError("Invalid layout reached the screen")
        return float(1. + np.sum(((v - self.domain.base) / np.maximum(self.domain.base, 1.))**2))

    def scores(self, points):
        return [self.score(v) for v in points]

    def adjust(self, v):
        key = tuple(v)
        if key in self.adjustments:
            raise ValueError("Duplicate adjustment")
        self.adjustments.add(key)
        return self.score(v)


class RoundingTests(unittest.TestCase):
    def test_grids_and_independent_photographic_anchors(self):
        d = b25_model.design()
        self.assertEqual(sorted(i for _, cols in grid.GROUPS for i in cols), list(layout.ACTIVE))
        for level in (0, 1, 2):
            g = grid.Grid(d, level)
            np.testing.assert_allclose(g.native(g.source), g.domain.base, atol=1.e-12)
            point = g.nearest()
            self.assertTrue(g.legal(point))
            self.assertEqual(len(grid._record(point, level)["grid"]), 14)
            for i, ev in grid.ANCHORS.items():
                alternative = grid._shift(point, (i,), (ev,))
                v = g.native(alternative)
                self.assertEqual(grid._record(alternative, level)["special"], [layout.NAMES[i]])
                self.assertAlmostEqual(control_toning.nits(v[i]), grid.SPECIAL[i])
                self.assertEqual(np.flatnonzero(v != g.native(point)).tolist(), [i])
        with self.assertRaisesRegex(ValueError, "saturation_pivot"):
            grid._record(grid._shift(point, (10,), (.231,)), 2)

    def test_curvature_and_ordering_repaired_together(self):
        d = b25_model.design()
        v = layout.Domain(d).base
        v[2:5] = control_landmarks.neutral([10., 10.2, 10.4])
        v[[6, 10, 15]] = [1., .999, 110.]
        v[11:15] = [.60, .65, .70, .80]
        source = layout.updated(d, v)
        self.assertGreater(max(b09_layout.peaks(source)), 15.)
        for level in (0, 1, 2):
            g = grid.Grid(source, level)
            self.assertFalse(g.legal(g.direct()))
            point = g.nearest()
            self.assertTrue(g.legal(point))
            repaired = layout.updated(d, g.native(point))
            self.assertLessEqual(max(b09_layout.peaks(repaired)), 15. + 1.e-12)
            self.assertTrue(np.all(np.diff(repaired.locations[2:5]) >= .1))

    def test_batched_search_and_finer_local_refinement(self):
        d = b25_model.design()
        studies = [grid.search(d, level, Screen(d)) for level in (0, 1)]
        studies = json.loads(json.dumps(studies, sort_keys=True, allow_nan=False))
        for s in studies:
            self.assertEqual(len(s["history"]), 2 * len(grid.GROUPS))
            self.assertTrue(all(r["adjusted"] <= 8 for r in s["history"]))
            self.assertTrue(any(c["direct"] for c in s["candidates"]))
            self.assertTrue(any(c["nearest"] for c in s["candidates"]))
        picks = grid.choose(studies)
        self.assertEqual(len({tuple(r["v"]) for r in picks}), 6)
        self.assertTrue(all(c["legal"] for c in picks))
        for nits in (.18 * grid.WHITE, 1000.):
            names = {layout.NAMES[i] for i, value in grid.SPECIAL.items() if value == nits}
            self.assertTrue(any(names.intersection(r["special"]) for r in picks))
        probes = grid.neighbors(d, picks[0], Screen(d))
        self.assertEqual(len(probes), 14)
        for name, sides in probes.items():
            x = picks[0]["grid"][name]
            for side, sign in (("lower", -1), ("upper", 1)):
                if sides[side]["value"] is None:
                    self.assertIsNone(sides[side]["ratio"])
                else:
                    self.assertGreater(sign * (sides[side]["value"] - x), 0.)
        closest = layout.updated(d, picks[0]["v"])
        refinement = grid.search(closest, 2, Screen(closest))
        local = grid.choose([refinement])
        self.assertEqual(len(local), 6)
        self.assertTrue(all(r["refined"] and r["legal"] for r in local))
        with self.assertRaises(ValueError):
            grid.choose([studies[0], refinement])
