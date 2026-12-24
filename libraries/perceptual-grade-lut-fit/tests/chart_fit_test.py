"""EXR exchange, image weighting and shared study inputs."""
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np
import OpenEXR
from scipy.spatial import cKDTree

from color_tools.perceptual_grade_lut_fit import (
    chart_fit, chart_weights, color_regions, full, full_search, generate_photo_weights as generator,
    linear, metric, objective, xyz,
)


class ExchangeTests(unittest.TestCase):
    def test_unmanaged_half_with_alpha_and_invalid_returns(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "grade.exr"
            planes = {k: np.full((2, 2), value, dtype=np.float16)
                      for k, value in zip("RGBA", [-2., .5, 12., 0.], strict=True)}

            def write(header=None):
                with OpenEXR.File(header or {}, dict(planes)) as image:
                    image.write(str(path))

            write()
            np.testing.assert_array_equal(xyz.read_image(path, 2), [[-2., .5, 12.]] * 4)
            with self.assertRaisesRegex(ValueError, "chart"):
                xyz.read_image(path, 3)
            write({"colorSpace": "sRGB"})
            with self.assertWarnsRegex(UserWarning, "sRGB"):
                xyz.read_image(path, 2)
            for key in ("dataWindow", "displayWindow"):
                write({key: (np.array([1, 1], np.int32), np.array([2, 2], np.int32))})
                with self.assertRaisesRegex(ValueError, key):
                    xyz.read_image(path, 2)
            planes["G"][0, 0] = np.inf
            write()
            with self.assertRaisesRegex(ValueError, "non-finite"):
                xyz.read_image(path, 2)
            del planes["G"]
            write()
            with self.assertRaisesRegex(ValueError, "R, G, and B"):
                xyz.read_image(path, 2)

    def test_signed_physical_metric_and_gradients(self):
        neutrals = np.array([0., .18, -.18, 1., -1., 1024., -1024.])[:, None] * xyz.WHITE
        signals = np.vstack((neutrals, [[.3, -.14, .01], [-10., -5., -7.], [700., 30., -5.]]))
        coords = np.asarray(metric.xyz_ucs(signals))
        np.testing.assert_allclose(coords, xyz.reference_ucs(signals), atol=2e-11, rtol=2e-12)
        for mode in chart_fit.MODES:
            np.testing.assert_array_equal(chart_fit.target_coordinates(signals, mode),
                                          xyz.reference_ucs(signals))
        np.testing.assert_array_equal(coords[:len(neutrals), 1:], 0.)
        np.testing.assert_allclose(coords[1:7:2, 0], -coords[2:7:2, 0], atol=1e-11)
        self.assertAlmostEqual(coords[3, 0], 100.)
        jacobian = jax.vmap(jax.jacrev(metric.xyz_ucs))(signals)
        self.assertTrue(np.isfinite(jacobian).all())
        rgb = np.random.default_rng(31).random((128, 3))
        np.testing.assert_allclose(xyz.reference_ucs(rgb @ linear.REC709_TO_XYZ_D65.T),
                                   metric.reference_ucs(rgb), atol=2e-11, rtol=2e-12)

    def test_target_region_boundaries_and_signed_errors(self):
        target = np.array([[24., 0., 0.], [25., 5., 0.], [50., -25., 0.], [75., 8., -1.]])
        candidate = target.copy()
        candidate[1] += [-3., 4., 0.]
        regions = color_regions.summarize_regions(target, candidate, color_regions.regions(target))
        self.assertEqual(regions["J<25, C<5"]["count"], 1)
        self.assertEqual(regions["0<=h<60"]["count"], 1)
        self.assertEqual(regions["0<=h<60, 25<=J<50, 5<=C<25"], {
            "count": 1, "mean_delta_e": 5., "p95_delta_e": 5.,
            "mean_signed_lightness": -3., "mean_signed_chroma": 4.,
        })
        self.assertEqual(regions["180<=h<240, 50<=J<75, C>=25"]["count"], 1)
        self.assertEqual(regions["300<=h<360, J>=75, 5<=C<25"]["count"], 1)
        self.assertEqual(regions["60<=h<120"]["count"], 0)
        self.assertIsNone(regions["60<=h<120"]["mean_delta_e"])


class ChartWeightTests(unittest.TestCase):
    def test_inverse_square_and_exact_hits(self):
        tree = cKDTree(np.array([[x, 0., 0.] for x in (1., 2., 4., 8., 16.)]))
        weights = np.zeros(5)
        distance = generator._add_chart_mass(weights, tree, np.array([[0., 0., 0.]]), .25)
        self.assertEqual(distance, .25)
        np.testing.assert_allclose(weights, .25 * np.array([64., 16., 4., 1., 0.]) / 85.)
        weights[:] = 0.
        generator._add_chart_mass(weights, tree, tree.data[[3]], .75)
        np.testing.assert_array_equal(weights, [0., 0., 0., .75, 0.])

    def test_photo_and_exposure_mass_on_both_halves(self):
        rgb = np.array([[2., -.125, .5], [-.5, .25, 16.]])
        base = rgb @ generator.REC2020_TO_XYZ.T
        points = (base[:, None, :] * np.exp2(np.arange(-2, 3))[None, :, None]).reshape(-1, 3)
        # Reverse the ordering in the second half to exercise pixel indexing.
        chart = xyz.Chart(np.vstack((points, points[::-1])), np.zeros(20, dtype=np.uint8),
                          np.arange(20) >= 10, ("test",), 0, "test-chart")
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{i}.exr" for i in range(2)]
            for index, path in enumerate(paths):
                planes = {k: np.full((1, 1 + 2 * index), value, dtype=np.float16)
                          for k, value in zip("RGB", rgb[index], strict=True)}
                with OpenEXR.File({}, planes) as image:
                    image.write(str(path))
            weights, distances = generator.generate_chart_weights(paths, chart, chunk_pixels=2)
            expected = np.tile([.05, .1, .2, .1, .05], 2)
            np.testing.assert_allclose(weights, np.r_[expected, expected[::-1]], atol=1e-14)
            np.testing.assert_allclose(distances, 0., atol=1e-11)
            profile = Path(tmp) / "weights.npz"
            chart_weights.write_profile(profile, chart, weights, 2, distances)
            loaded, info = chart_weights.load_profile(profile, chart)
            np.testing.assert_allclose(loaded, weights)
            self.assertEqual(info["photo_count"], 2)
            with self.assertRaisesRegex(ValueError, "source chart"):
                chart_weights.load_profile(profile, replace(chart, digest="wrong"))
            with self.assertRaisesRegex(ValueError, "positive photo mass"):
                chart_weights.write_profile(profile, chart, weights * chart.holdout, 2, distances)
            with self.assertRaises(ValueError):
                chart_weights.load_profile(paths[0], chart)


class StudyInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chart = xyz.load_chart(os.environ["FIT_CHART"])
        cls.weights, cls.profile = chart_weights.load_profile(os.environ["FIT_PROFILE"], cls.chart)

    def test_packaged_weights_match_buck_chart(self):
        self.assertEqual(self.chart.size, 256)
        self.assertEqual(self.profile["photo_count"], 26)
        for mask in self.chart.halves():
            mass = self.weights[mask]
            self.assertEqual(len(mass), 32768)
            self.assertAlmostEqual(mass.sum(), 1.)
            self.assertTrue(np.any(mass == 0.))
            self.assertGreater(np.count_nonzero(mass), 10000)
        summary = chart_fit.coverage(self.chart, self.weights)
        for half in summary.values():
            self.assertAlmostEqual(sum(half["regional_mass"].values()), 1.)
            self.assertGreater(half["effective_samples"], 1.)
            self.assertLess(half["effective_samples"], half["supported_pixels"])

    def test_multistart_controls(self):
        for count in (0, 129):
            with self.assertRaises(ValueError):
                full_search.initial_points(chart_mode="aces", count=count)
        for mode, width in (("xyz", 62), ("aces", 69)):
            with self.subTest(mode=mode):
                starts = full_search.initial_points(chart_mode=mode)
                self.assertEqual(starts.shape, (128, width))
                standard = full_search.initial_points(chart_mode=mode, count=32)
                np.testing.assert_array_equal(standard, np.vstack((starts[:16], starts[64:80])))
                np.testing.assert_array_equal(standard[0], full.to_unit(full.DEFAULTS)[:width])
                np.testing.assert_array_equal(full_search.initial_points(chart_mode=mode, count=1),
                                              standard[:1])
                if mode == "aces":
                    limits = np.asarray(full.from_unit(standard[1]))[full.OUTPUT][3:6]
                    np.testing.assert_allclose(limits, 1.25)
                self.assertEqual(len(np.unique(starts, axis=0)), 128)
                self.assertTrue(all(full.warp_certified_unit(z) for z in starts))
                kodak = full.to_unit(full_search.warm_settings())[:width]
                self.assertFalse(any(np.array_equal(z, kodak) for z in starts))
                if mode == "aces":
                    pixels = self.chart.pixels[::257]
                    scene = pixels @ linear.XYZ_D65_TO_AP1.T
                    target = chart_fit.target_coordinates(pixels, mode)
                    mass = self.weights[::257]
                    gradient = objective.unit_value_gradient.lower(starts[0], scene, target, mass).compile()
                    for i, point in enumerate(starts):
                        loss, slope = gradient(point, scene, target, mass)
                        self.assertTrue(np.isfinite(loss) and np.all(np.isfinite(slope)), i)

    def test_training_inputs_exclude_holdout_and_zero_mass(self):
        supported = ~self.chart.holdout & (self.weights > 0.)
        target = self.chart.pixels * np.exp2(.25)
        expected = xyz.reference_ucs(target[supported])
        target[~supported] = np.nan
        for mode in chart_fit.MODES:
            with self.subTest(mode=mode):
                scene, coords, mass = chart_fit.training_inputs(self.chart, target, self.weights, mode)
                np.testing.assert_array_equal(scene, self.chart.pixels[supported] @ linear.XYZ_D65_TO_AP1.T)
                np.testing.assert_array_equal(coords, expected)
                np.testing.assert_array_equal(mass, self.weights[supported])

    def test_masked_statistics_report_original_pixel_coordinates(self):
        residual = np.zeros((9, 3))
        residual[[0, 3, 7], 0] = [10., 8., 3.]
        mask = np.arange(9) > 0
        weights = np.ones(9)
        weights[3] = 0.
        uniform = chart_fit._statistics(residual, mask, 3)
        weighted = chart_fit._statistics(residual, mask, 3, weights)
        self.assertEqual(uniform["worst_pixel"], {"x": 0, "y": 1})
        self.assertEqual(weighted["worst_pixel"], {"x": 1, "y": 2})
        self.assertAlmostEqual(uniform["loss"], (8.**2 + 3.**2) / 8.)
        self.assertAlmostEqual(weighted["loss"], 3.**2 / 7.)
