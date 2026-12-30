"""Check additive response statistics and outlier leverage without changing study weights."""
import unittest
import numpy as np

from color_tools.perceptual_grade_lut_fit import jmh_trio_census as c


class CensusTests(unittest.TestCase):
    def test_conditional_masses(self):
        rng = np.random.default_rng(210)
        scene = rng.uniform(.1, .8, (128, 3))
        scene[::3, 2] = -.2
        mass = np.arange(1., 129.)
        indices = np.arange(500, 628)
        delta = rng.normal(size=(5, 128, 3))
        delta[1, -1] *= 1.e6
        transform = np.eye(5)
        transform[2, 1] = -.5
        rows = c.census(scene, mass, indices, delta, transform)
        all_rows = rows["all"]
        self.assertEqual(all_rows["samples"], 128)
        self.assertEqual(rows["signed"]["samples"], 43)
        self.assertAlmostEqual(rows["signed"]["weight"] + rows["nonnegative"]["weight"], 1.)
        self.assertEqual(all_rows["leverage"][1]["index"], 627)
        self.assertGreater(all_rows["leverage"][1]["peak_fraction"], .99)
        self.assertGreater(all_rows["overlap"][2], .999)
        self.assertLess(all_rows["without_peaks"]["overlap"][2], .8)
        np.testing.assert_allclose(np.add(rows["signed"]["gram"], rows["nonnegative"]["gram"]),
                                   all_rows["gram"], atol=1.e-8)
        expected = c.study._gram(delta, mass / mass.sum())
        np.testing.assert_allclose(transform @ expected @ transform.T, all_rows["gram"], atol=1.e-8)

    def test_absent_group_and_dead_sliders(self):
        scene = np.ones((1, 3))
        delta = np.zeros((5, 1, 3))
        delta[0, 0, 0] = 1.
        rows = c.census(scene, np.ones(1), np.array([81]), delta, np.eye(5))
        self.assertNotIn("signed", rows)
        self.assertEqual(rows["all"]["unique"], [1., 0., 0.])
        self.assertIsNone(rows["all"]["leverage"][1])
        self.assertIsNone(rows["all"]["without_peaks"])
        self.assertIsNone(c._summary([rows["all"]])["without_peaks"])
        with self.assertRaises(ValueError):
            c.census(scene, np.zeros(1), np.array([81]), delta, np.eye(5))
