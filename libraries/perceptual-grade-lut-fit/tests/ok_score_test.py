"""Selection-independent replay, physical travel and metric scaling."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    linear, ok_model, ok_score, ok_train, pg01_spec, xyz,
)


class ReplayTests(unittest.TestCase):
    def test_inverse_counts_pixels_including_zero_weight_and_signed_sources(self):
        source = np.array([[-.1, 0., 0.], [1., 1., 1.], [0., 0., 0.]])
        recovered = source.copy()
        recovered[:2] += 1.e-6
        probes = ok_score.inverse_probes(source, recovered, np.array([0., .5, 1.5]))
        self.assertEqual(probes["samples"], 3)
        self.assertEqual(probes["failures"], 2)
        self.assertEqual(probes["nonnegative_failures"], 1)
        self.assertEqual(probes["supported_failures"], 1)
        self.assertEqual(probes["photo_fraction"], .25)

    def test_scoring_recovers_the_training_objective_in_both_modes(self):
        pixels = np.array([[x, .1, .2] for x in (.12, .23, .42, .51)])
        chart = xyz.Chart(pixels, np.zeros(4), np.array([False, True, False, True]), ("all",), 2, "test")
        mass = np.array([.6, .15, .4, .85])
        target = np.full((4, 3), .16) * linear.WHITE_XYZ
        scene = pixels @ linear.XYZ_D65_TO_AP1.T
        d = ok_model.design("oklch-plus")
        for mode in ("xyz", "aces"):
            keep = ~chart.holdout
            mse = ok_train.normalization(ok_train.viewed(scene[keep], mode), target[keep], mass[keep])
            scores, inverse, _ = ok_score.chart_scores(
                d, d.reset, mode, mse, (chart, target, mass, {}), validation=False)
            np.testing.assert_allclose(list(scores["train"].values()), 1., atol=1.e-10)
            self.assertLess(inverse["error"], 2.e-8)
            self.assertNotEqual(scores["holdout"], scores["uniform_holdout"])
            _, _, tail = ok_score.chart_scores(d, d.reset, mode, mse, (chart, target, mass, {}), validation=True)
            self.assertEqual(tail["input"], tail["graded"])

    def test_travel_reserves_hue_and_tone_neighbors(self):
        d = ok_model.design("cam")
        t = ok_score.remaining(d, pg01_spec.DEFAULTS)
        self.assertAlmostEqual(t["warp_radial_hue_offset_blue"][1], (60. - pg01_spec.MIN_HUE_GAP) / 360.)
        self.assertEqual(t["merged_black_level"], [0., 1.])
        self.assertLess(sum(t["input_midtones_ev"]), 1.)
        with self.assertRaises(ValueError):
            ok_score.losses(np.zeros((1, 3)), np.zeros(1), np.ones(3))
