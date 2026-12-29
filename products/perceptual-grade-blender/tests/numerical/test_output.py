"""PG 0.1 Output is per consuming node, separate from the open Grade."""
import unittest

import numpy as np

from color_tools.kernel import Settings, OutputSettings, prepare, output_rgb, inspect_output_rgb
from color_tools.kernel.output import GAMUTS, capacity_pixels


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

    def test_signed_density_ray_and_extremes(self):
        rng = np.random.default_rng(726)
        rgb = rng.uniform(-1., 1., (2500, 3)) * np.exp2(rng.uniform(-30., 30., (2500, 1)))
        pixels = np.column_stack([rgb, rng.random(len(rgb))])
        for space in GAMUTS:
            self.assertFalse(capacity_pixels(space).flags.writeable)
            chart = prepare(Settings(space=space))
            src = chart._encode(rgb)
            for density, knee in ((-.613, 0.), (0., .65), (1., .99999)):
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
