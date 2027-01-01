"""PG 0.1.4 Output is per consuming node, separate from the open Grade."""
from dataclasses import replace
import unittest

import numpy as np

from color_tools.kernel import Settings, OutputSettings, prepare, output_rgb, inspect_output_rgb
from color_tools.kernel.output import GAMUTS, _capacity, _compress_chart, capacity_pixels
from color_tools.kernel.pg012_capacity import TABLE


class OutputTests(unittest.TestCase):
    def test_open_grade_and_independent_clip(self):
        rgba = np.array([[2000., 900., 600., .25], [-1., -2., -.1, -.75],
                         [.5, 1., -.1, .5], [0., 0., 0., 0.]])
        np.testing.assert_array_equal(prepare(Settings()).forward_rgb(rgba), rgba)
        self.assertEqual(OutputSettings().compression_coefficient, 1.)
        self.assertTrue(inspect_output_rgb(rgba)[2][2])
        disabled = OutputSettings(compression_enabled=False)
        np.testing.assert_array_equal(output_rgb(rgba, disabled), rgba)
        self.assertFalse(inspect_output_rgb(rgba, disabled)[2].any())
        opened, mapped, affected = inspect_output_rgb(rgba, replace(disabled, clip_negative=True))
        np.testing.assert_array_equal(opened, rgba)
        np.testing.assert_array_equal(affected, [False, True, True, False])
        np.testing.assert_array_equal(mapped[:, :3], np.maximum(0., rgba[:, :3]))
        np.testing.assert_array_equal(mapped[:, 3], rgba[:, 3])

    def test_compression_reach_calibration(self):
        for index, space in enumerate(GAMUTS):
            table = TABLE[index].astype(np.float64)
            base = _capacity(table, np.array([0.]), np.array([50.]))[0]
            q = np.array([[50., x * base, 0.] for x in (0., .85, 1., 1.2, 100.)])
            for protection in (0., .85, .99):
                partial = OutputSettings(protection=protection, compression_reach=.5)
                half = q.copy()
                _compress_chart(half, partial, space)
                self.assertAlmostEqual(half[3, 1] / base, 1.)
                self.assertGreater(half[4, 1], base)
            full = q.copy()
            active = _compress_chart(full, OutputSettings(), space)
            np.testing.assert_array_equal(active, [False, False, True, True, True])
            np.testing.assert_array_equal(full[:2], q[:2])
            self.assertAlmostEqual(full[2, 1] / base, .85 + .15 / 2.**(1. / 1.2))
            self.assertTrue(np.all(full[:, 1] <= base))

    def test_density_preserves_compressed_fraction_at_new_lightness(self):
        ja = np.array([-100., -20., 10., 40., 100., 500.])
        hue = np.array([-170., -90., -10., 0., 90., 150.])
        direction = np.column_stack((np.cos(np.radians(hue)), np.sin(np.radians(hue))))
        for index, space in enumerate(GAMUTS):
            table = TABLE[index].astype(np.float64)
            base = _capacity(table, hue, abs(ja))
            for relative in (.25, .6, 1., 1.2, 5., 1000.):
                src = np.column_stack((ja, relative * base[:, None] * direction))
                for density in (-.6, 0., 1.):
                    previous = relative
                    for travel in (0., .001, .25, .5, .99, 1.):
                        settings = OutputSettings(protection=.5, compression_reach=travel,
                                                  compression_density=density)
                        q = src.copy()
                        active = _compress_chart(q, settings, space)
                        np.testing.assert_array_equal(active, np.full(len(src), relative > .5 and travel > 0.))
                        # Independent, unscaled form of the shoulder at moderate inputs.
                        excess = max(relative - .5, 0.)
                        fraction = min(relative, .5 + excess / (
                            1. + settings.compression_coefficient * (excess / .5)**1.2)**(1. / 1.2))
                        delta = fraction / (1. + fraction) - relative / (1. + relative)
                        light = ja * np.exp2(4. * density * delta)
                        limit = _capacity(table, hue, abs(q[:, 0]))
                        np.testing.assert_allclose(q[:, 0], light, rtol=1.e-12)
                        np.testing.assert_allclose(q[:, 1:] / limit[:, None],
                                                   fraction * direction, rtol=1.e-12, atol=1.e-14)
                        measured = np.linalg.norm(q[:, 1:], axis=1) / limit
                        self.assertTrue(np.all(measured <= previous + 1.e-12))
                        previous = measured
                    self.assertTrue(np.all(previous <= 1. + 1.e-12))

    def test_sparse_compression_matches_full_atlas_across_hues_and_protection(self):
        rng = np.random.default_rng(814)
        j = rng.choice([-1., 1.], 4096) * np.exp2(rng.uniform(-15., 14., 4096))
        hue = rng.uniform(-180., 180., len(j))
        direction = np.column_stack((np.cos(np.radians(hue)), np.sin(np.radians(hue))))
        for index, space in enumerate(GAMUTS):
            table = TABLE[index].astype(np.float64)
            self.assertGreater(table[:, 3:].min(), 0.)
            capacity = _capacity(table, hue, abs(j))
            for protection, reach, density in ((0., .5, -.6), (.85, 1., 0.), (.99, 1., 1.)):
                settings = OutputSettings(protection=protection, compression_reach=reach,
                                          compression_density=density)
                relative = rng.uniform(0., 2., len(j))
                relative[::4] = 0.
                relative[1::4] = protection
                relative[2::4] = protection + .001
                source = np.column_stack((j, (relative * capacity)[:, None] * direction))
                actual = source.copy()
                active = _compress_chart(actual, settings, space)
                excess = np.maximum(0., relative - protection)
                divisor = 1. + settings.compression_coefficient * (excess / (1. - protection))**1.2
                fraction = np.minimum(relative, protection + excess / divisor**(1. / 1.2))
                delta = fraction / (1. + fraction) - relative / (1. + relative)
                expected_j = j * np.exp2(4. * density * delta)
                radii = fraction * _capacity(table, hue, abs(expected_j))
                np.testing.assert_array_equal(active, relative > protection)
                np.testing.assert_array_equal(actual[~active], source[~active])
                np.testing.assert_allclose(actual[:, 0], expected_j, rtol=1.e-12)
                np.testing.assert_allclose(actual[:, 1:], radii[:, None] * direction,
                                           rtol=1.e-12, atol=1.e-12)

    def test_zero_capacity_and_bypass(self):
        for index, space in enumerate(GAMUTS):
            table = TABLE[index].astype(np.float64)
            base = _capacity(table, np.array([0.]), np.array([50.]))[0]
            src = np.array([[0., 0., 0.], [0., 6., -8.], [50., .25 * base, 0.],
                            [-50., .5 * base, 0.]])
            for enabled, travel in ((False, 1.), (True, 0.), (True, .25), (True, 1.)):
                for density in (-.6, 1.):
                    settings = OutputSettings(compression_enabled=enabled, protection=.5, compression_reach=travel,
                                              compression_density=density)
                    q = src.copy()
                    with np.errstate(divide="raise", invalid="raise"):
                        mask = _compress_chart(q, settings, space)
                    np.testing.assert_array_equal(mask, [False, enabled and travel > 0., False, False])
                    expected = src.copy()
                    if enabled and travel:
                        expected[1] = 0.
                    np.testing.assert_array_equal(q, expected)

    def test_signed_density_and_extremes(self):
        rng = np.random.default_rng(726)
        rgb = rng.uniform(-1., 1., (2500, 3)) * np.exp2(rng.uniform(-30., 30., (2500, 1)))
        pixels = np.column_stack([rgb, rng.random(len(rgb))])
        for space in GAMUTS:
            self.assertFalse(capacity_pixels(space).flags.writeable)
            chart = prepare(Settings(space=space))
            src = chart._encode(rgb)
            for density, protection in ((-.6, 0.), (0., .85), (1., .99)):
                with self.subTest(space=space, density=density):
                    settings = OutputSettings(protection=protection, compression_density=density)
                    opened, result, affected = inspect_output_rgb(pixels, settings, space)
                    self.assertTrue(affected.any())
                    np.testing.assert_array_equal(opened, pixels)
                    np.testing.assert_array_equal(result[:, 3], pixels[:, 3])
                    np.testing.assert_array_equal(result[~affected], pixels[~affected])
                    self.assertTrue(np.isfinite(result).all())
                    dst = chart._encode(result[:, :3])
                    np.testing.assert_array_equal(np.sign(dst[:, 0]), np.sign(src[:, 0]))
                    delta = np.abs(dst[:, 0]) - np.abs(src[:, 0])
                    epsilon = 1.e-8 * np.maximum(1., abs(src[:, 0]))
                    self.assertTrue(np.all(delta * np.sign(density) <= epsilon))
                    if not density:
                        self.assertTrue(np.all(abs(delta) <= epsilon))
                    clipped = output_rgb(pixels, replace(settings, clip_negative=True), space)
                    np.testing.assert_array_equal(clipped[:, :3], np.maximum(result[:, :3], 0.))

    def test_output_is_shape_preserving_and_invalid_input_fails(self):
        settings = OutputSettings(protection=.55, compression_reach=.7, compression_density=.25)
        pixels = np.array([[.1, -.1, 2., .5], [1., 1., 1., .125]])
        flat = output_rgb(pixels, settings)
        np.testing.assert_array_equal(flat[1], pixels[1])
        np.testing.assert_allclose(output_rgb(pixels[0], settings), flat[0])
        np.testing.assert_allclose(output_rgb(pixels[None], settings), flat[None])
        for bad in ((1., 2., 3.), (1., 2., np.nan, .5)):
            with self.assertRaises(ValueError):
                output_rgb(bad)
        for density in (-.601, 1.001):
            with self.assertRaises(ValueError):
                OutputSettings(compression_density=density)
