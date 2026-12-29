"""The A02 reference in the B25 study uses the existing production equations."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import a02_reference, a02_spec, b22_model, b25_a02, b25_fit


class A02BaselineTests(unittest.TestCase):
    def test_start_budget_and_physical_edit_parity(self):
        self.assertEqual(b25_a02.CODE, a02_reference.CODE)
        self.assertIs(b25_a02.DESIGN, a02_reference.DESIGN)
        scene = np.array([[.25, .18, .04], [-.16, .23, .63], [5., 2., 1.]])
        starts = b25_a02.starts
        for mode in ("xyz", "aces"):
            jobs = list(starts(mode))
            b22 = b22_model.design()
            matched = list(b25_fit.starts(b22, mode))
            self.assertEqual(len(jobs), b25_fit.BUDGET[0])
            d = b25_a02.DESIGN
            np.testing.assert_array_equal(jobs[0][2], d.origin)
            for (_, i, z), (_, j, point) in zip(jobs, matched, strict=True):
                self.assertEqual(i, j)
                self.assertAlmostEqual(z[0] - d.origin[0], point[0] - b22.origin[0])
                theta = b25_a02.settings(z, mode)
                controls = b25_a02.controls(theta, mode)
                sliders = controls["grade"] | (controls["output"] or {})
                actual = b25_a02.model.grade(theta, scene, design=d, display=mode == "aces")
                expected = a02_reference.evaluate_ap1(scene, sliders, gamut="ap1" if mode == "aces" else None)
                np.testing.assert_allclose(actual, expected, atol=1.e-11, rtol=1.e-11)
                if mode == "aces":
                    self.assertEqual(set(sliders), set(a02_spec.DEFAULTS))
                    if i:
                        self.assertGreater(sliders["output_shared_limit"], 1.)
                else:
                    self.assertIsNone(controls["output"])

    def test_position_cost_applies_only_to_open_controls(self):
        d = b25_a02.DESIGN
        cost = b25_a02.reserve(d, "aces", .008)
        self.assertEqual(cost.penalty(d.origin)[0], 0.)
        z = d.origin.copy()
        z[d.mask("aces") & ~d.mask("xyz")] = 1.
        self.assertEqual(cost.penalty(z)[0], 0.)
        z[0] = .01
        value, gradient = cost.penalty(z)
        self.assertGreater(value, 0.)
        self.assertLess(gradient[0], 0.)
        self.assertEqual(np.count_nonzero(gradient), 1)
