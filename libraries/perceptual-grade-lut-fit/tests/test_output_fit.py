"""Fitter parity with the generated float32 DCTL and independent NumPy replay."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from tests.support import cone_reference as cone, dctl_reference, oracle as host

from color_tools.perceptual_grade_lut_fit import (
    ap1_guard, full, full_search, linear, objective, optimizer, output_fit, slopes,
)


class OutputFitTests(unittest.TestCase):
    def test_matched_starts_and_bounds(self):
        self.assertEqual(len(output_fit.MODELS), 20)
        sequence = full_search.initial_points()
        common = np.vstack((sequence[:32], sequence[64:96]))
        for variant, model in output_fit.MODELS.items():
            with self.subTest(variant=variant):
                points = optimizer.initial_points(variant)
                self.assertEqual(points.shape, (64, 63 + 3 * model.uses_slope + bool(model.gamut)))
                np.testing.assert_array_equal(points[:, :63], common[:, :63])
                if model.gamut:
                    np.testing.assert_array_equal(points[:, -1], common[:, -1])
                self.assertEqual("gamut_softness" in model.NAMES, model.gamut is not None)
                np.testing.assert_allclose(model.from_unit(points[0]), model.DEFAULTS, atol=1e-10)
                self.assertIs(objective.controls(model.DEFAULTS, variant), model)
                native = np.asarray(jax.vmap(model.from_unit)(points))
                for point, theta in zip(points, native, strict=True):
                    np.testing.assert_allclose(model.to_unit(theta), point, atol=1e-10)
                if model.uses_slope:
                    self.assertTrue(np.all(native[:, 65] >= native[:, 64] + 1.))
                    invalid = model.DEFAULTS.copy()
                    invalid[65] = invalid[64]
                    with self.assertRaises(ValueError):
                        model.to_unit(invalid)
                    end = points[0].copy()
                    end[64:66] = [1., .5]
                    np.testing.assert_array_equal(model.from_unit(end)[64:66], [1093., 1094.])
                    self.assertTrue(np.all(np.isfinite(model.to_unit(model.from_unit(end)))))
        self.assertTrue(all(full.warp_certified_unit(point) for point in common))

    def test_all_output_paths_match_float32_host(self):
        levels = np.array([0., -23., 2., 7., 33., 57., 96., 128., 330., 800., 1080., 1120.])
        hue = np.deg2rad(np.arange(len(levels)) * 73.)
        radii = abs(levels) * np.array([0., 2., 3., .17, 1.5, .7, 3., 1.1, .9, .5, .28, .12])
        wire = cone.response(levels, radii * np.cos(hue), radii * np.sin(hue)).astype("f4")
        state = cone.appearance(wire)
        physical = np.column_stack((state.ja, state.q[:, 1:]))
        for model in output_fit.MODELS.values():
            stage = "output_" + model.family.removeprefix("density-").replace("-", "_")
            for softness in ((0., .27) if model.gamut else (0.,)):
                with self.subTest(stage=stage, gamut=model.gamut, softness=softness):
                    settings = dict(limitToGamut=int(bool(model.gamut)), gamutSoftness=softness,
                                    outputGamut=list(ap1_guard.GAMUTS).index(model.gamut or "ap1"),
                                    saturationKnee=.31)
                    strength = "chromaCompressionStrength" if model.chroma_mode else "saturationCompressionStrength"
                    settings[strength] = 1.6
                    theta = model.DEFAULTS.copy()
                    if model.uses_slope:
                        settings.update(compressionSlope=-.26, slopeSofteningKnee=.82,
                                        shadowSlopeTransition=13., highlightSlopeTransition=300.)
                        theta[60:66] = [-.26, .31, 1.6, .82, 13., 300.]
                    else:
                        settings.update(subtractiveDensity=.17)
                        theta[60:63] = [.17, .31, 1.6]
                    if model.gamut:
                        theta[-1] = softness
                    chart = model.apply_output(physical, theta)
                    np.testing.assert_allclose(chart, model.reference_output(physical, theta),
                                               rtol=1e-9, atol=2e-9)
                    expected = np.asarray(ap1_guard.decode(chart)) @ linear.AP1_TO_XYZ_D65.T
                    error = np.max(abs(host.run(stage, wire, settings) - expected), axis=1)
                    self.assertLessEqual(np.max(error / dctl_reference.tolerance(expected)), 1.)

    def test_slope_derivatives_include_zero_slope_and_transitions(self):
        physical = np.array([[0., 0., 0.], [1.25, 8., -1.], [-40., -40., 12.],
                             [95., 150., 75.], [340., -600., -310.], [1100., 900., 400.]])
        for curve, chroma_mode in (("rational", False), ("exponential", False), ("rational", True)):
            def value(params):
                return jnp.sum(slopes.output(physical, params, curve, chroma_mode))

            for slope in (0., -.34, .31):
                with self.subTest(curve=curve, chroma_mode=chroma_mode, slope=slope):
                    controls = np.array([slope, .28, 1.7, .74, 12., 310.])
                    gradient = jax.grad(value)(controls)
                    for axis, step in enumerate([1.e-6] * 4 + [1.e-4, 1.e-3]):
                        delta = np.zeros_like(controls)
                        delta[axis] = step
                        plus = slopes.reference_output(physical, controls + delta, curve, chroma_mode)
                        minus = slopes.reference_output(physical, controls - delta, curve, chroma_mode)
                        np.testing.assert_allclose(gradient[axis], np.sum(plus - minus) / (2. * step),
                                                   rtol=2e-5, atol=2e-6)

    def test_signed_extremes_and_chroma_intersection(self):
        rng = np.random.default_rng(2020)
        levels = np.r_[0., slopes.WHITE, -slopes.WHITE, rng.uniform(-1200., 1200., 300)]
        physical = np.column_stack((levels, rng.normal(0., 600., (len(levels), 2))))
        for shadow, highlight in ((1., 2.), (10., 985.), (1093., 1094.)):
            for slope in (-.4, 0., .4):
                for knee, soft_knee in ((0., 2.), (2., 0.), (.4, .4), (2., 2.)):
                    for strength in (0., 4.):
                        controls = np.array([slope, knee, strength, soft_knee, shadow, highlight])
                        result = slopes.output(physical, controls, "rational", True)
                        expected = slopes.reference_output(physical, controls, "rational", True)
                        np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-8)
                        np.testing.assert_array_equal(np.sign(result[:, 0]), np.sign(levels))
