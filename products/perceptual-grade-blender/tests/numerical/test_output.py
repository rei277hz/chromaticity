"""PG 0.1.1 Output is per consuming node, separate from the open Grade."""
import unittest

import numpy as np

from color_tools.kernel import Settings, OutputSettings, prepare, output_rgb, inspect_output_rgb
from color_tools.kernel.output import GAMUTS, _capacity, _compress_chart, capacity_pixels
from color_tools.kernel.pg011_capacity import TABLE


class OutputTests(unittest.TestCase):
    def test_open_grade_and_independent_clip(self):
        rgba = np.array([[2000., 900., 600., .25], [-1., -2., -.1, -.75],
                         [.5, 1., -.1, .5], [0., 0., 0., 0.]])
        np.testing.assert_array_equal(prepare(Settings()).forward_rgb(rgba), rgba)
        np.testing.assert_array_equal(output_rgb(rgba), rgba)
        self.assertFalse(inspect_output_rgb(rgba)[2].any())
        opened, mapped, affected = inspect_output_rgb(rgba, OutputSettings(clip_negative=True))
        np.testing.assert_array_equal(opened, rgba)
        np.testing.assert_array_equal(affected, [False, True, True, False])
        np.testing.assert_array_equal(mapped[:, :3], np.maximum(0., rgba[:, :3]))
        np.testing.assert_array_equal(mapped[:, 3], rgba[:, 3])

    def test_density_preserves_compressed_fraction_at_new_lightness(self):
        # At the boundary with a half-capacity knee, excess = width = B/2.
        # The shoulder retains B/8. Full and half Strength give 5/8 and 13/16.
        ja = np.array([-100., -20., 10., 40., 100., 500.])
        hue = np.array([-170., -90., -10., 0., 90., 150.])
        direction = np.column_stack((np.cos(np.radians(hue)), np.sin(np.radians(hue))))
        for index, space in enumerate(GAMUTS):
            table = TABLE[index].astype(np.float64)
            base = _capacity(table, hue, abs(ja))
            src = np.column_stack((ja, base[:, None] * direction))
            for strength, fraction in ((1., 5./8.), (.5, 13./16.)):
                for density in (-.6, 0., 1.):
                    with self.subTest(space=space, strength=strength, density=density):
                        q = src.copy()
                        active = _compress_chart(q, OutputSettings(strength, .5, density), space)
                        self.assertTrue(active.all())
                        delta = fraction / (1. + fraction) - .5
                        light = ja * np.exp2(4. * density * delta)
                        limit = _capacity(table, hue, abs(light))
                        np.testing.assert_allclose(q[:, 0], light, rtol=1.e-12)
                        np.testing.assert_allclose(q[:, 1:] / limit[:, None],
                                                   fraction * direction, rtol=1.e-12, atol=1.e-14)

    def test_zero_capacity_and_knee_bypass(self):
        for index, space in enumerate(GAMUTS):
            table = TABLE[index].astype(np.float64)
            base = _capacity(table, np.array([0.]), np.array([50.]))[0]
            src = np.array([[0., 0., 0.], [0., 6., -8.], [50., .25 * base, 0.],
                            [-50., .5 * base, 0.]])
            for strength in (0., .25, 1.):
                for density in (-.6, 1.):
                    with self.subTest(space=space, strength=strength, density=density):
                        q = src.copy()
                        with np.errstate(divide="raise", invalid="raise"):
                            mask = _compress_chart(q, OutputSettings(strength, .5, density), space)
                        np.testing.assert_array_equal(mask, [False, strength > 0., False, False])
                        expected = src.copy()
                        expected[1, 1:] *= 1. - strength
                        np.testing.assert_array_equal(q, expected)

    def test_signed_density_and_extremes(self):
        rng = np.random.default_rng(726)
        rgb = rng.uniform(-1., 1., (2500, 3)) * np.exp2(rng.uniform(-30., 30., (2500, 1)))
        pixels = np.column_stack([rgb, rng.random(len(rgb))])
        for space in GAMUTS:
            self.assertFalse(capacity_pixels(space).flags.writeable)
            chart = prepare(Settings(space=space))
            src = chart._encode(rgb)
            for density, knee in ((-.6, 0.), (0., .65), (1., .99999)):
                with self.subTest(space=space, density=density):
                    settings = OutputSettings(1., knee, density)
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
                    clipped = output_rgb(pixels, OutputSettings(1., knee, density, True), space)
                    np.testing.assert_array_equal(clipped[:, :3], np.maximum(result[:, :3], 0.))

    def test_output_is_shape_preserving_and_invalid_input_fails(self):
        settings = OutputSettings(.7, .55, .25)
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
