"""Shared rendering contracts for visual reviews. No image preference metric."""
from itertools import product
import os
from pathlib import Path
import unittest

import numpy as np
import PyOpenColorIO as ocio

from color_tools.color_core import linear
from color_tools.perceptual_grade_lut_fit import review_render as render


COLOR = Path(os.environ["REVIEW_COLOR"])


class Rendering(unittest.TestCase):
    def test_scene_conversion_preserves_signed_hdr_and_white(self):
        for gamut, space in (("rec709", "Linear Rec.709"), ("ap1", "ACEScg")):
            to_rgb = render.XYZ_TO_RGB[gamut]
            np.testing.assert_allclose(to_rgb @ linear.xyz(linear.D65), [1., 1., 1.], atol=1.e-12)
            for rgb in ([0., 0., 2.], [-.02, 1.2, .07], [1., 0., 0.]):
                expected = linear.convert_rgb(rgb, "Linear Rec.2020", space)
                np.testing.assert_allclose(to_rgb @ np.asarray(linear.rgb_to_xyz("Linear Rec.2020")) @ rgb, expected, atol=1.e-12)

    def test_display_conversion(self):
        # Below the sRGB breakpoint the exact linear segment is essential.
        light = np.array([0., .001, .0031308, .18, 1.])
        np.testing.assert_allclose(render.srgb(light ** (1. / 2.4), "Rec.1886"),
                                   [0., .01292, .040449936, .46135613, 1.], atol=1.e-7)
        values = np.array([-.1, .02, .6, 1.5])
        np.testing.assert_array_equal(render.srgb(values, "sRGB"), [0., .02, .6, 1.])
        with self.assertRaises(ValueError):
            render.srgb(np.array([np.nan]), "sRGB")
        with self.assertRaises(ValueError):
            render.srgb(values, "Unknown")

    def test_agx_and_khronos_against_native_srgb(self):
        blender = ocio.Config.CreateFromFile(str(COLOR / "config.ocio"))
        views = render.processors(COLOR)
        rgb = np.array([[-.1, .5, 1.3], [.18, .18, .18], [1., 2., 3.], [.05, .01, 0.]], dtype=np.float32)
        for name in ("Khronos", "AgX"):
            _, space, display, view = render.VIEWS[name]
            expected = rgb.copy()
            blender.getProcessor(space, "sRGB", view, ocio.TRANSFORM_DIR_FORWARD).getDefaultCPUProcessor().applyRGB(expected)
            codes = render.display_codes(name, rgb, views, None)
            np.testing.assert_allclose(render.srgb(codes, display), np.clip(expected, 0., 1.), atol=5.e-5)

    def test_matched_reference_at_both_swatches(self):
        for family, shape in product(("power", "pivot", "tail"), (-.75, .75)):
            settings = render.controls(family, shape, 1.)
            s, k = (settings["matched"][key] for key in ("strength", "knee"))
            self.assertTrue(0. < s <= 1. and 0. <= k <= .99999)
            for u in (1., 2.):
                original = s * (u - k) * (1. - (1. + np.sqrt((u - k) / (1. - k))) ** -2)
                self.assertAlmostEqual(original, .72 * render.removed(u, family, .55, shape), places=12)
                self.assertAlmostEqual(render.removed(u, family, .55, 0.), render.removed(u, "original", .55, 0.))
