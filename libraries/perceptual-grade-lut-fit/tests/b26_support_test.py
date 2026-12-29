"""B26 paired attribution, common support and frozen selection invariants."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import b26_support as study


class SupportTests(unittest.TestCase):
    def test_polar_components_recover_ucs_distance(self):
        points = np.array([[1., 0., 0.], [2., 3., 4.], [2., 3., 0.], [4., 1., 2.]])
        target = np.array([[2., 3., 4.], [2., 0., 0.], [2., -2., 0.], [1., -7., 4.]])
        parts = study.components(points, target)
        np.testing.assert_allclose(parts[:3], [[1., 25., 0.], [0., 25., 0.], [0., 1., 24.]])
        np.testing.assert_allclose(parts.sum(axis=1), ((points - target)**2).sum(axis=1))

    def test_signed_bins_and_extreme_positions(self):
        before = np.array([[1., 1., 0.], [0., 0., 0.], [20., 2., 0.]])
        scene = np.array([[1., -1., 0.], [0., 0., 0.], [1., 2., 3.]])
        predictions = dict(a02=np.ones((3, 3)), b25=np.array([[3., 0., 0.], [0., 0., 0.], [1., 2., 0.]]))
        result = study.breakdown(before, scene, np.array([0, 0, 1]), ("a", "b"),
                                 np.zeros_like(scene), predictions, np.array([2., 1., 3.]), [1, 5, 7], .5)
        for rows in result["bins"].values():
            self.assertAlmostEqual(sum(r["mass"] for r in rows), 1.)
            self.assertAlmostEqual(sum(r["percent"] for r in rows), result["total"]["percent"])
            for row in rows:
                self.assertAlmostEqual(sum(row["parts"].values()), row["percent"])
        self.assertAlmostEqual(result["bins"]["ap1"][1]["mass"], 1. / 3.)
        self.assertEqual(result["regressions"][0]["pixel"], 1)
        self.assertEqual(result["improvements"][0]["pixel"], 5)

    def test_mix_and_conditional_gap(self):
        def cell(label, mass, rate):
            return dict(label=label, mass=mass, delta=mass * rate, conditional=dict(a02=2., b25=2. + rate))

        first = [cell("common", .25, 2.), cell("gone", .75, 4.)]
        second = [cell("new", .5, -1.), cell("common", .5, 4.)]
        result = study.decompose(first, second)
        self.assertEqual(result["overlap"], .25)
        self.assertEqual(result["effects"], dict(mix=.75, within=.75, holdout_only=-3., validation_only=-.5))
        self.assertEqual(result["matched"]["holdout"]["percent"], 100.)
        self.assertEqual(result["matched"]["validation"]["percent"], 200.)
        disjoint = study.decompose(first[1:], second[:1])
        self.assertIsNone(disjoint["matched"]["validation"]["percent"])

    def test_omission_selection_ignores_both_evaluation_charts(self):
        trials = {key: [dict(start=i, objective=o, holdout=5. - o, validation=4. - o)
                        for i, o in enumerate(values)] for key, values in (("a02", [1., 3.]), ("b25", [3., 2.]))}
        options = study.sensitivity(trials)
        self.assertEqual([(r["a02"], r["b25"]) for r in options], [(0, 1), (1, 1), (0, 0)])
        self.assertEqual(options[0]["holdout"], -25.)
