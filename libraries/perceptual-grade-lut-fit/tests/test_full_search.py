import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import full, full_search, optimizer


class FullSearchTests(unittest.TestCase):
    def test_deterministic_certified_starts_and_warm_settings(self):
        starts = full_search.initial_points()
        self.assertEqual(starts.shape, (128, 64))
        np.testing.assert_array_equal(starts, full_search.initial_points())
        self.assertEqual(len(np.unique(starts, axis=0)), len(starts))
        self.assertTrue(np.all((0. <= starts) & (starts <= 1.)))
        self.assertTrue(all(full.warp_certified_unit(point) for point in starts))
        warm = full_search.warm_settings()
        np.testing.assert_array_equal(warm[:full.WARP.start], full_search.TONE_WARM_SETTINGS)
        self.assertEqual(warm[full.NAMES.index("subtractive_density")], 0.)
        np.testing.assert_allclose(full.from_unit(starts[0]), full.DEFAULTS, atol=1e-10)
        np.testing.assert_allclose(full.from_unit(starts[1]), warm, atol=1e-10)

    def test_density_and_shoulder_fits_share_the_same_first_32_starts(self):
        variants = (
            "full-density-after-rational",
            "full-density-after-exponential",
            "full-density-after-gradual-rational",
            "full-density-after-gradual-exponential",
        )
        starts = [optimizer.initial_points(variant) for variant in variants]
        self.assertTrue(all(points.shape == (128, len(full.NAMES)) for points in starts))
        for points in starts[1:]:
            np.testing.assert_array_equal(starts[0][:32], points[:32])

    def test_certificate_blocks_geometry_while_other_sliders_improve(self):
        initial = full.to_unit(full.DEFAULTS)
        radius = full.NAMES.index("warp_radial_spread_30")
        contrast = full.NAMES.index("saturation_contrast")
        target = initial.copy()
        target[radius] += .4
        target[contrast] += .31
        # A synthetic certificate with a known boundary lets the test assert
        # that the costly objective is never called on a rejected candidate.
        limit = initial[radius] + .06
        radius_index = radius - full.WARP.start
        boundary = initial.copy()
        boundary[radius] = limit
        native_limit = full.warp_from_unit(boundary)[radius_index]
        evaluated = {}

        def certified(native):
            return native[radius_index] <= native_limit

        def quadratic(z, ap1, targets):
            native = full.warp_from_unit(z)
            self.assertTrue(certified(native))
            delta = z - target
            value = np.dot(delta, delta)
            evaluated[value] = native
            return value, 2. * delta

        def decode_with_roundoff(z):
            settings = np.array(full.from_unit(z), copy=True)
            settings[radius] = np.nextafter(full.warp_from_unit(z)[radius_index], np.inf)
            return settings

        with patch.object(full_search.warp, "certified", side_effect=certified):
            result = full_search.solve(quadratic, initial, None, None, decode=decode_with_roundoff)
        np.testing.assert_array_equal(result["settings"][full.WARP], evaluated[result["jax_loss"]])
        winner = full.to_unit(result["settings"])
        self.assertLessEqual(winner[radius], limit + 1e-14)
        self.assertGreater(winner[radius], limit - .001)
        self.assertAlmostEqual(winner[contrast], target[contrast], places=6)
        self.assertGreater(result["certificate_rejections"], 0)
        self.assertAlmostEqual(result["jax_loss"], np.sum((winner - target)**2))

    def test_finite_best_at_iteration_limit(self):
        initial = full.to_unit(full.DEFAULTS)
        target = initial.copy()
        target[:3] += .1

        def quadratic(z, ap1, targets):
            delta = z - target
            return np.dot(delta, delta), 2. * delta

        with patch.object(full_search, "MAX_ITERATIONS", 1):
            result = full_search.solve(quadratic, initial, None, None)
        self.assertFalse(result["converged"])
        self.assertEqual(result["termination"], "iteration limit")
        self.assertEqual(result["iterations"], 1)
        self.assertGreaterEqual(result["evaluations"], 2)
        self.assertTrue(0. < result["jax_loss"] < np.sum((initial - target)**2))
