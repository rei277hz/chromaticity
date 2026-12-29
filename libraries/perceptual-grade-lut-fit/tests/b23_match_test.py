"""Check B23 slider matches, including the full display pipeline."""
import os
from pathlib import Path
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import b20_short, b22_spec, b23_match, review_render


class MatchTests(unittest.TestCase):
    def test_strata_keep_rare_pixels_and_frame_weights(self):
        mask = np.arange(100000) < 5
        indices, weights = b23_match._sample(mask)
        again, _ = b23_match._sample(mask)
        np.testing.assert_array_equal(indices, again)
        self.assertEqual(mask[indices].sum(), 5)
        self.assertAlmostEqual(np.sum(weights ** 2), len(mask))

    def test_full_frame_refinement_and_bounds(self):
        pixels = np.random.default_rng(100).random((20000, 3))

        # This linear renderer has an analytic bounded solution. Noise on the
        # target makes the sampled and full-frame optima slightly different.
        def render(values, controls, q):
            if q == b23_match.RESET:
                s, k = controls
                self.assertTrue(0. <= s <= 1. and 0. <= k <= b22_spec.KNEE_MAX)
                return np.column_stack((s * values[:, 0], k * values[:, 1], values[:, 2]))
            return np.column_stack((values[:, 0] * values[:, 2], 1.2 * values[:, 1], values[:, 2]))

        controls, baseline, loss = b23_match._fit(pixels, render, .30)
        weights = pixels[:, 0] ** 2
        self.assertAlmostEqual(controls[0], np.average(pixels[:, 2], weights=weights), places=7)
        self.assertAlmostEqual(controls[1], b22_spec.KNEE_MAX, places=7)
        self.assertLess(loss, baseline)

    def test_no_difference_retains_the_original(self):
        frame = np.zeros((20, 3))
        result = b23_match._fit(frame, lambda pixels, controls, q: pixels.copy(), .875)
        self.assertEqual(result, (b23_match.ORIGINAL, 0., 0.))

    def test_real_display_matches(self):
        host = os.environ["B23_HOST"]
        opendrt = os.environ["B23_OPENDRT"]
        color = Path(os.environ["B23_COLOR"])
        views = review_render.processors(color)
        for view, q in (("Khronos", .30), ("OpenDRT", .875)):
            gamut, _, display, _ = review_render.VIEWS[view]
            matrix = review_render.XYZ_TO_RGB[gamut]
            primaries = np.array([[1., .03, .01], [0., 2., .01], [.001, .001, .15],
                                  [.15, -.03, .01], [.18, .18, .18], [0., 0., 0.]])
            xyz = (primaries @ np.linalg.inv(matrix).T).reshape(2, 3, 3)
            result = b23_match.match(xyz, view, q, host, opendrt, color)

            def image(s, k, softness):
                output = review_render.stream([host, gamut, str(s), str(k), str(softness), "0"], xyz)
                codes = review_render.display_codes(view, output @ matrix.T, views, opendrt)
                return b20_short.oklab(255. * review_render.srgb(codes, display))

            target = image(.72, .55, q)
            for field, s, k in (("original_mse", .72, .55), ("mse", result["strength"], result["knee"])):
                measured = np.mean(np.sum((image(s, k, .75) - target) ** 2, axis=-1))
                self.assertAlmostEqual(result[field], measured, places=12)
            self.assertLess(result["mse"], result["original_mse"])
