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
        self.assertEqual(output_fit.COMPARISON_VARIANTS, (output_fit.DIRECT, output_fit.DIRECT_DENSITY))
        sequence = full_search.initial_points()
        common = np.vstack((sequence[:32], sequence[64:96]))
        for variant, model in output_fit.MODELS.items():
            with self.subTest(variant=variant):
                points = optimizer.initial_points(variant)
                self.assertEqual(points.shape, (64, 69 if model.density else 72 if model.focus else 65))
                np.testing.assert_array_equal(points[:, :62], common[:, :62])
                np.testing.assert_allclose(model.from_unit(points[0]), model.DEFAULTS, atol=1e-10)
                self.assertIs(objective.controls(model.DEFAULTS, variant), model)
                native = np.asarray(jax.vmap(model.from_unit)(points))
                for point, theta in zip(points, native, strict=True):
                    np.testing.assert_allclose(model.to_unit(theta), point, atol=1e-10)
                if model.density:
                    direct = output_fit.MODELS[output_fit.DIRECT]
                    self.assertEqual(model.NAMES[62:], ("focus_density", *direct.NAMES[-6:]))
                    baseline = direct.initial_points()
                    np.testing.assert_array_equal(points[:, :63], baseline[:, :63])
                    np.testing.assert_array_equal(points[:, -6:], baseline[:, -6:])
                    np.testing.assert_array_equal(native[:, 62], points[:, 62])
                    for index, value in ((60, 2.01), (61, 4.01), (62, -.01), (62, 1.01), (63, -1.), (68, 101.)):
                        invalid = model.DEFAULTS.copy()
                        invalid[index] = value
                        with self.assertRaises(ValueError):
                            model.to_unit(invalid)
                    continue
                self.assertEqual(model.NAMES[63:65], ("slope_shadow_ja", "slope_highlight_ja"))
                np.testing.assert_array_equal(points[:, 63:65], common[:, 63:65])
                self.assertTrue(np.all(native[:, 64] >= native[:, 63] + 1.))
                self.assertTrue(np.all(abs(native[:, 62]) * native[:, 60] <= .9 + 1.e-12))
                invalid = model.DEFAULTS.copy()
                for knee, m in ((.9, 1.), (1.5, .6), (2., .45)):
                    invalid[60], invalid[62] = knee, m
                    np.testing.assert_allclose(model.from_unit(model.to_unit(invalid)), invalid, atol=1.e-10)
                    invalid[62] += .01
                    with self.assertRaises(ValueError):
                        model.to_unit(invalid)
                if model.focus:
                    for index, value in ((62, -.01), (66, -1. if model.direct else -101.), (71, 101.)):
                        invalid = model.DEFAULTS.copy()
                        invalid[index] = value
                        with self.assertRaises(ValueError):
                            model.to_unit(invalid)
                invalid = model.DEFAULTS.copy()
                invalid[64] = invalid[63]
                with self.assertRaises(ValueError):
                    model.to_unit(invalid)
                end = points[0].copy()
                end[63:65] = [1., .5]
                np.testing.assert_array_equal(model.from_unit(end)[63:65], [1093., 1094.])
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
            stage = "output_" + model.family.replace("-", "_")
            with self.subTest(stage=stage):
                settings = dict(limitToGamut=0, outputGamut=0, saturationKnee=.31,
                                chromaCompressionStrength=1.6)
                theta = model.DEFAULTS.copy()
                theta[60:62] = [.31, 1.6]
                if model.focus:
                    prefix = "directJ" if model.direct else "focusJ"
                    offsets = [-81., 35., -42., 15., 93., -25.]
                    if model.direct:
                        offsets = [0., 12., 85., 65., 41., 100.]
                    settings.update(zip((f"{prefix}{h}" for h in range(30, 360, 60)), offsets, strict=True))
                    if model.density:
                        settings.update(focusDensity=.93, saturationKnee=1.2)
                        theta[60], theta[62:] = 1.2, [.93, *offsets]
                    else:
                        settings.update(maximumSlope=.93, shadowSlopeTransition=13., highlightSlopeTransition=300.,
                                        focusDistance=.6)
                        theta[62:] = [.93, 13., 300., .6, *offsets]
                else:
                    settings.update(compressionSlope=-.86, shadowSlopeTransition=13.,
                                    highlightSlopeTransition=300.)
                    theta[62:] = [-.86, 13., 300.]
                chart = model.apply_output(physical, theta)
                np.testing.assert_allclose(chart, model.reference_output(physical, theta),
                                           rtol=1e-9, atol=2e-9)
                expected = np.asarray(ap1_guard.decode(chart)) @ linear.AP1_TO_XYZ_D65.T
                error = np.max(abs(host.run(stage, wire, settings) - expected), axis=1)
                self.assertLessEqual(np.max(error / dctl_reference.tolerance(expected)), 1.)

    def test_density_derives_direct_path_for_every_knee(self):
        direct, density = (output_fit.MODELS[name] for name in output_fit.COMPARISON_VARIANTS)
        physical = np.array([[1., 100., 0.], [-50., 20., 120.], [150., -350., 50.], [1050., 2500., 200.]])
        theta = density.DEFAULTS.copy()
        theta[-6:] = [0., 25., 50., 75., 100., 10.]
        for knee in (0., .4, .9, 1.5, 2.):
            for amount in (0., .4, 1.):
                theta[60], theta[62] = knee, amount
                maximum = amount * (.9 / max(.9, knee))
                baseline = np.r_[theta[:62], maximum, 10., 985., 1., theta[-6:]]
                np.testing.assert_array_equal(density.path_controls(theta), baseline[60:])
                expected = direct.reference_output(physical, baseline)
                np.testing.assert_allclose(density.apply_output(physical, theta), expected, rtol=1.e-9, atol=2.e-9)
                np.testing.assert_allclose(density.reference_output(physical, theta), expected, rtol=1.e-9, atol=2.e-9)

    def test_density_knee_and_steering_gradients(self):
        model = output_fit.MODELS[output_fit.DIRECT_DENSITY]
        physical = np.array([[3., 50., 12.], [-39., 170., 80.], [1015., 2100., 80.]])
        theta = model.DEFAULTS.copy()
        theta[60:63] = [1.2, 1.5, .72]
        gradient = jax.grad(lambda p: jnp.sum(model.apply_output(physical, p)))(theta)
        for index in (60, 61, 62):
            delta = np.zeros_like(theta)
            delta[index] = 1.e-5
            plus = model.reference_output(physical, theta + delta)
            minus = model.reference_output(physical, theta - delta)
            np.testing.assert_allclose(gradient[index], np.sum(plus - minus) / 2.e-5, rtol=2.e-5, atol=2.e-6)

    def test_steering_derivatives_include_zero_slope_transitions_and_offsets(self):
        angles = np.deg2rad(np.arange(30., 360., 60.))
        colors = np.column_stack(([1.25, -40., 95., 53., -29., 14.],
                                  80. * np.cos(angles), 80. * np.sin(angles)))
        physical = np.vstack((colors, [[0., 0., 0.], [340., -600., -310.], [1100., 900., 400.]]))
        for path in ([0., 12., 310.], [-.94, 12., 310.], [.71, 12., 310.],
                     [.83, 12., 310., .84, -10., 35., -20., 15., -30., 25.],
                     [.85, 12., 310., .84, 10., 35., 20., 15., 30., 25.]):
            focus = len(path) == 10
            direct = focus and min(path[4:]) >= 0.

            def value(params):
                return jnp.sum(slopes.output(physical, params, focus=focus, direct=direct))

            controls = np.array([.28, 1.7, *path])
            gradient = jax.grad(value)(controls)
            steps = [1.e-6] * 3 + [1.e-4, 1.e-3] + ([1.e-6] + [1.e-4] * 6 if focus else [])
            for axis, step in enumerate(steps):
                with self.subTest(path=path, axis=axis):
                    delta = np.zeros_like(controls)
                    delta[axis] = step
                    plus = slopes.reference_output(physical, controls + delta, focus=focus, direct=direct)
                    minus = slopes.reference_output(physical, controls - delta, focus=focus, direct=direct)
                    np.testing.assert_allclose(gradient[axis], np.sum(plus - minus) / (2. * step),
                                               rtol=2e-5, atol=2e-6)

    def test_signed_extremes_and_chroma_intersection(self):
        rng = np.random.default_rng(2020)
        levels = np.r_[0., -100., 100., slopes.WHITE, -slopes.WHITE, rng.uniform(-1200., 1200., 300)]
        physical = np.column_stack((levels, rng.normal(0., 600., (len(levels), 2))))
        paths = [[slope, *edges] for edges in ((1., 2.), (10., 985.), (1093., 1094.))
                 for slope in (-1., -.45, 0., .45, 1.)]
        paths.extend([[.45, *edges, d, *([u] * 6)] for edges in ((1., 2.), (10., 985.), (1093., 1094.))
                      for d, u in ((.25, -100.), (4., 100.), (1., 0.))])
        for path in paths:
            focus = len(path) == 10
            for knee in (0., .4, .9, 2.):
                if abs(path[0]) * knee > .9:
                    continue
                for strength in (0., 4.):
                    controls = np.array([knee, strength, *path])
                    result = slopes.output(physical, jnp.asarray(controls), focus=focus)
                    expected = slopes.reference_output(physical, controls, focus=focus)
                    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-8)
                    np.testing.assert_array_equal(np.sign(result[:, 0]), np.sign(levels))

    def test_endpoint_gradients_and_signed_slope_equivalence(self):
        physical = np.array([[0., 200., 0.], [-1., 93., 2.], [65., -92., 1.], [120., 135., -20.],
                             [400., 1., 590.], [slopes.WHITE, 330., 450.], [1100., 900., 50.]])
        for m in (-1., -.4, -.1, 0., .3, .4, 1.):
            fixed = jnp.array([.2, 1.8, m, 31., 330.])
            focus = jnp.array([.2, 1.8, abs(m), 31., 330., .25, *([100. if m < 0. else -100.] * 6)])
            np.testing.assert_allclose(slopes.output(physical, focus, focus=True),
                                       slopes.output(physical, fixed), atol=1.e-10, rtol=0.)
            if m >= 0.:
                direct = focus.at[-6:].set(0.)
                np.testing.assert_allclose(slopes.output(physical, direct, direct=True, gamut="unused"),
                                           slopes.output(physical, fixed), atol=1.e-10, rtol=0.)
            gradient = jax.grad(lambda p: jnp.sum(slopes.output(physical, p, focus=True)))(focus)
            self.assertTrue(np.all(np.isfinite(gradient)))
