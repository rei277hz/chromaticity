"""External EXR exchange, image weighting and independent fit evaluation."""
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np
import OpenEXR
from scipy.spatial import cKDTree

from color_tools.grading_image_study.chart_io import write_xyz
from color_tools.perceptual_grade_lut_fit import (
    chart_fit, chart_weights, color_regions, full, full_search, generate_photo_weights as generator,
    linear, metric, objective, optimizer, oracle, xyz,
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


class ChartFitTests(unittest.TestCase):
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
        for mode, width in (("xyz", 65), ("aces", 72)):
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
                if mode == "xyz":
                    theta = np.asarray(chart_fit._decode_open(starts[-1]))
                    np.testing.assert_allclose(theta[full.OUTPUT], full.DEFAULTS[full.OUTPUT])
                # Every start must admit a finite first step, including the wide Sobol draws.
                pixels = self.chart.pixels[::257]
                scene = pixels @ linear.XYZ_D65_TO_AP1.T
                target = chart_fit.target_coordinates(pixels, mode)
                mass = self.weights[::257]
                fn = chart_fit._open_gradient if mode == "xyz" else objective.unit_value_gradient
                gradient = fn.lower(starts[0], scene, target, mass).compile()
                for i, point in enumerate(starts):
                    loss, slope = gradient(point, scene, target, mass)
                    self.assertTrue(np.isfinite(loss) and np.all(np.isfinite(slope)), i)

    def test_identity_and_known_grade_forward(self):
        scene = self.chart.pixels[::71] @ linear.XYZ_D65_TO_AP1.T
        pixels, coords = chart_fit.replay(full.DEFAULTS, scene, "xyz")
        np.testing.assert_allclose(pixels, self.chart.pixels[::71], atol=2e-9)
        np.testing.assert_allclose(coords, xyz.reference_ucs(self.chart.pixels[::71]), atol=1e-9)
        self.assertTrue(np.any(pixels < 0.))
        self.assertGreater(np.max(pixels), 10.)
        theta = full.DEFAULTS.copy()
        theta[0] = .3
        theta[full.NAMES.index("saturation_contrast")] = 1.05
        theta[full.OUTPUT][3:6] = 1.3
        opened, direct = chart_fit.replay(theta, scene, "xyz")
        pixels, displayed = chart_fit.replay(theta, scene, "aces")
        self.assertGreater(np.max(np.abs(opened - pixels)), .1)
        ap1 = oracle.scene(theta, scene, variant="full", limit_to_gamut=True, gamut="ap1")
        self.assertGreaterEqual(np.min(ap1), -1e-10)
        linear_rgb = np.clip(oracle.display_encoded(ap1), 0., 1.)**2.4
        np.testing.assert_array_equal(pixels, linear_rgb @ linear.REC709_TO_XYZ_D65.T)
        np.testing.assert_allclose(oracle.replay(theta, scene)[1], displayed, atol=1e-10)
        np.testing.assert_allclose(chart_fit.target_coordinates(opened, "xyz"), direct)
        np.testing.assert_allclose(chart_fit.target_coordinates(pixels, "aces"), displayed)
        np.testing.assert_allclose(objective.compiled_shape(theta, scene), linear_rgb,
                                   atol=5e-4, rtol=0.)

    def test_exposure_fit_and_frozen_holdout_export(self):
        for mode in chart_fit.MODES:
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                grade = Path(tmp) / "exposure.exr"
                exposed = self.chart.pixels * np.exp2(.25)
                if mode == "aces":
                    ap1 = oracle.scene(full.DEFAULTS, exposed @ linear.XYZ_D65_TO_AP1.T,
                                       variant="full", limit_to_gamut=True, gamut="ap1")
                    rgb = np.clip(oracle.display_encoded(ap1), 0., 1.)**2.4
                    exposed = rgb @ linear.REC709_TO_XYZ_D65.T
                write_xyz(grade, exposed, self.chart.size)
                target = xyz.read_image(grade, self.chart.size)
                changed = target.copy()
                changed[self.chart.holdout | (self.weights == 0.)] = 0.
                training = chart_fit.training_inputs(self.chart, target, self.weights, mode)
                other = chart_fit.training_inputs(self.chart, changed, self.weights, mode)
                for a, b in zip(training, other, strict=True):
                    np.testing.assert_array_equal(a, b)
                scene, reference, mass = training
                start, _ = chart_fit.prepare_worker(*training, mode, 1, max_iterations=20)
                result = start(0)
                _, coords = chart_fit.replay(full.DEFAULTS, scene, mode)
                reset = optimizer.replay_loss(coords - reference, mass)
                self.assertLess(result["reference_loss"], .1 * reset)
                self.assertEqual(result["nonfinite_trials"], 0)
                self.assertIs(chart_fit.select_best([result], training, mode), result)
                self.assertIs(chart_fit.select_best([result], other, mode), result)
                exact = chart_fit.select_best([result], (scene, coords, mass), mode)
                self.assertIsNone(exact["start"])
                np.testing.assert_array_equal(exact["settings"], full.DEFAULTS)

                output = Path(tmp) / "output"
                chart_fit.finish(self.chart, grade, target, mode, self.weights, self.profile,
                                 [{"records": [result]}], None, output)
                report = json.loads((output / "report.json").read_text())
                best = report["best"]
                self.assertEqual(best["start"], 0)
                self.assertEqual(len(best["settings"]), 65 if mode == "xyz" else 72)
                self.assertEqual("ocio" in report, mode == "aces")
                if mode == "aces":
                    self.assertEqual(report["ocio"]["applied_to"], "candidate only")
                domain = "display" if mode == "aces" else "scene"
                self.assertEqual(report["output"]["target_and_export"], f"{domain}-linear XYZ D65")
                self.assertEqual(report["output"]["limit_to_gamut"], mode == "aces")
                self.assertEqual(report["output"]["gamut"], "ap1" if mode == "aces" else None)
                residuals = np.load(output / "residuals.npy", allow_pickle=False)
                self.assertEqual(residuals.shape, (256, 256, 3))
                residuals = residuals.reshape(-1, 3)
                written = xyz.read_image(output / "fitted.exr", self.chart.size)
                expected, coords = chart_fit.replay(
                    result["settings"], self.chart.pixels @ linear.XYZ_D65_TO_AP1.T, mode)
                np.testing.assert_array_equal(expected.astype(np.float32), written)
                reference = chart_fit.target_coordinates(target, mode)
                np.testing.assert_allclose(residuals, coords - reference, atol=1e-10)
                exported = chart_fit.target_coordinates(written, mode) - reference
                np.testing.assert_allclose(exported, residuals, atol=.01)
                for name, mask in zip(("fit", "holdout"), self.chart.halves(), strict=True):
                    self.assertAlmostEqual(best[name]["weighted"]["loss"],
                                           optimizer.replay_loss(residuals[mask], self.weights[mask]))
                    self.assertAlmostEqual(best[name]["unweighted"]["loss"],
                                           optimizer.replay_loss(residuals[mask], None))
                    self.assertEqual(set(best[name]["unweighted_by_region"]), set(self.chart.regions))
                    for score in (report["reset"], best):
                        regions = score[name]["unweighted_by_target_region"]
                        counts = {key: row["count"] for key, row in regions.items()}
                        self.assertEqual(sum(n for key, n in counts.items() if "," in key), 32768)
                        self.assertEqual(sum(counts[key] for key in ("C<5", "5<=C<25", "C>=25")), 32768)
                    neutral = mask & (np.linalg.norm(reference[:, 1:], axis=1) < 5.)
                    self.assertEqual(best[name]["unweighted_by_target_region"]["C<5"],
                                     color_regions.summarize(reference[neutral], coords[neutral]))
