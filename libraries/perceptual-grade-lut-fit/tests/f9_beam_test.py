"""Train-only rounding with matched starts, ties and two-sided support."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import f9_beam as beam, f9_layout as layout, f9_model as model


def position(design, index, value):
    v = list(design.locations)
    v[index] = value
    return replace(design, locations=tuple(v))


def winner(design, **fields):
    return dict(placement=dict(expanded=False, boundaries=[], **fields), design=design.fields(),
                units=[design.origin.tolist()])


class GroupedGridTest(unittest.TestCase):
    def test_atomic_moves_and_ties(self):
        d = layout.snap(layout.seed(model.Design(black="rational", ties=("midtones", "fade-tone", "highlights"))))
        options = list(beam.moves(d, (0, 1, 7), False))
        self.assertEqual(len(set(options)), 26)
        for item in options:
            self.assertEqual(item.locations[1], item.locations[4])
            self.assertEqual(item.locations[4], item.locations[6])
            self.assertEqual(item.locations[7], item.locations[8])
            self.assertEqual(layout.snap(item), item)
        # These two adjacent knots need to rise together.
        x = position(d, 3, layout._native(3, -2.5))
        self.assertIsNone(layout.neighbors(x, 3)[1])
        both = [v for v in beam.moves(x, (1, 3), False)
                if v.locations[1] > x.locations[1] and v.locations[3] > x.locations[3]]
        self.assertEqual(len(both), 1)

    def test_boundary_parent_rejected(self):
        for d in (position(model.BASELINE, 5, 100.), position(model.BASELINE, 9, 0.),
                  model.Design(shapes=(.65, 2., .7))):
            blocked = beam.beam([], winner(d), 1)
            self.assertIsNone(blocked["nearest"])
            self.assertIsNone(blocked["best"])
            self.assertTrue(blocked["errors"])
        stale = winner(model.BASELINE)
        stale["placement"]["boundaries"] = ["toning_exponent"]
        self.assertIsNone(beam.beam([], stale, 1)["best"])

    def compare(self, parent, *, failure=None):
        calls = []
        inputs = np.ones((1324, 3))
        rows = [("xyz", parent.origin, (inputs, inputs, np.ones(len(inputs))), 2.)]

        def fit(data, d, steps, *, fixed, workers, scales, expanded):
            self.assertTrue(fixed)
            self.assertEqual(workers, 3)
            self.assertFalse(expanded)
            n = len(data[0][2][2])
            self.assertTrue((n, steps) in ((1024, 0), (1024, 55), (1324, 55)))
            if n == 1324 and failure and failure(d):
                raise FloatingPointError("Synthetic neighbor failure")
            self.assertNotIn((n, steps, d), calls)
            calls.append((n, steps, d))
            self.assertEqual(data[0][-1], 2.)
            if steps and sum(1 for length, limit, _ in calls if n == length and limit == steps) > 1:
                self.assertEqual(scales, [n])
            ratio = 1. + abs(d.locations[10] - .6) + abs(d.locations[5] - 95.) * .01
            return d, dict(ratio=ratio, ratios=[ratio], iterations=steps, evaluations=steps+1,
                           stop="synthetic", scales=[n])

        with patch.object(beam.place, "joint", side_effect=fit), patch.object(
                beam, "GROUPS", (("transition", (5,)), ("pivot", (10,)))):
            result = beam.beam(rows, winner(parent), 3)
        json.dumps(result, allow_nan=False)
        self.assertLessEqual(len(result["history"]), 6)
        self.assertTrue(all(h["refits"] <= 16 and h["retained"] <= 16 for h in result["history"]))
        return result

    def test_nearest_and_winner_comparisons(self):
        d = layout.seed(model.Design(ties=("highlights",), black="quadratic"))
        result = self.compare(d)
        nearest = result["nearest"]
        chosen = result["best"]
        self.assertEqual(nearest["design"], layout.snap(d).fields())
        self.assertLess(chosen["ratio"], nearest["ratio"])
        self.assertAlmostEqual(chosen["grid"][10], .6)
        self.assertEqual(chosen["grid"][5], 85.)
        self.assertEqual([r["index"] for r in chosen["neighbors"]], list(layout.independent(d)))
        self.assertTrue(all(r["lower"] > 0. and r["upper"] > 0. for r in chosen["neighbors"]))

    def test_rounded_boundary_and_missing_support(self):
        d = position(model.BASELINE, 5, 99.)
        result = self.compare(d)
        self.assertIsNone(result["nearest"])
        self.assertEqual(result["best"]["grid"][5], 95.)
        result = self.compare(d, failure=lambda item: item.locations[5] == 100.)
        self.assertIsNone(result["nearest"])
        self.assertEqual(result["best"]["grid"][5], 90.)
        self.assertTrue(any("Neighbor" in e["reason"] for e in result["errors"]))
