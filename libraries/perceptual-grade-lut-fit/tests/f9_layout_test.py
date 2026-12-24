"""Shared landmark domains, rounded moves and the boundary exclusion rule."""
from dataclasses import replace
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import f9_layout as layout, f9_model as model


def change(d, i, value):
    loc = list(d.locations)
    loc[i] = value
    return replace(d, locations=tuple(loc))


class LayoutTest(unittest.TestCase):
    def test_deterministic_seeds_and_jacobian(self):
        self.assertEqual(len(set(layout.TIES)), 10)
        self.assertEqual(layout.seed(model.BASELINE), model.BASELINE)
        for tags in layout.TIES:
            d = replace(model.BASELINE, ties=tags)
            seeds = [layout.seed(d, i, continuous_shapes=True) for i in range(8)]
            self.assertEqual(len(set(seeds)), 8)
            self.assertEqual(seeds[-1], layout.seed(d, 7, continuous_shapes=True))
            for expanded in (False, True):
                domain = layout.Domain(seeds[2], continuous_shapes=True, expanded=expanded)
                self.assertEqual(len(domain.active), 14 - len(tags))
                point = domain.unit()
                values, jac = domain.unpack(point)
                np.testing.assert_allclose(values, domain.base, atol=1.e-12)
                self.assertEqual(np.linalg.matrix_rank(jac), len(point))
                for k, delta in enumerate(np.eye(len(point)) * 1.e-6):
                    plus, _ = domain.unpack(point + delta)
                    minus, _ = domain.unpack(point - delta)
                    np.testing.assert_allclose((plus - minus) / 2.e-6, jac[:, k], atol=1.e-7)
                for edge in (np.zeros_like(point), np.ones_like(point)):
                    corner, _ = domain.unpack(edge)
                    self.assertTrue(domain.valid(corner))
                    extreme = layout.updated(d, corner)
                    self.assertIn("shadow_transition", layout.boundaries(extreme, expanded=expanded))
        with self.assertRaises(ValueError):
            layout.seed(model.Design(ties=("fade-tone", "fade-toning")))
        with self.assertRaises(ValueError):
            layout.seed(model.BASELINE, 8)

    def test_boundary_rules(self):
        d = model.BASELINE
        self.assertEqual(layout.boundaries(d), [])
        self.assertEqual(layout.boundaries(d, continuous_shapes=True), ["toning_exponent"])
        q = change(d, 9, 0.)
        self.assertEqual(layout.boundaries(q, expanded=True), ["black_fraction"])
        for kind in ("quadratic", "rational", "spline"):
            removed = model.Design(black=kind)
            self.assertEqual(removed.locations[9], 0.)
            self.assertNotIn(9, layout.independent(removed))
            self.assertEqual(layout.boundaries(removed), [])
            self.assertEqual(layout.neighbors(layout.snap(removed), 9), (None, None))
        edge = change(d, 6, 80. - 4.e-5)
        self.assertEqual(layout.boundaries(edge), ["black_endpoint"])
        self.assertEqual(layout.boundaries(edge, expanded=True), [])
        self.assertEqual(layout.boundaries(change(d, 6, 80. - 5.e-5)), [])
        hard = change(d, 5, 100.)
        self.assertEqual(layout.boundaries(hard, expanded=True), ["shadow_transition"])
        self.assertIsNone(layout.neighbors(layout.snap(hard), 5, expanded=True)[1])
        edge = change(d, 3, d.locations[4] - .1)
        self.assertEqual(layout.boundaries(edge), ["toning_low_midtones", "toning_midtones"])
        rounded = layout.snap(edge)
        self.assertGreater(rounded.locations[4], rounded.locations[3])
        self.assertIsNone(layout.neighbors(rounded, 3)[1])

    def test_rounded_grids(self):
        rounded = layout.snap(model.BASELINE)
        np.testing.assert_allclose(layout.grid_values(rounded),
                                   [-9., -2., -6.5, -4., -2., 70., 60., 2., 1.5, .25, .5])
        for tags in layout.TIES:
            d = layout.seed(replace(model.BASELINE, ties=tags))
            rounded = layout.snap(d)
            self.assertEqual(rounded, layout.snap(rounded))
            if "midtones" in tags:
                self.assertEqual(rounded.locations[1], rounded.locations[4])
            if "highlights" in tags:
                self.assertEqual(rounded.locations[7], rounded.locations[8])
            if "fade-tone" in tags or "fade-toning" in tags:
                i = 1 if "fade-tone" in tags else 4
                self.assertEqual(rounded.locations[i], rounded.locations[6])
                self.assertNotIn(6, layout.independent(rounded))
            values = layout.grid_values(rounded)
            for index in layout.independent(d):
                for sign, other in zip((-1, 1), layout.neighbors(rounded, index), strict=True):
                    self.assertIsNotNone(other)
                    self.assertEqual(other, layout.snap(other))
                    self.assertAlmostEqual(layout.grid_values(other)[index] - values[index],
                                           sign * layout.STEPS[index])
