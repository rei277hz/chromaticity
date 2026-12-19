"""Open composition and separate, peak-preserving Output."""
import unittest

import numpy as np

from color_tools.perceptual_grade_reference import (
    BakeStack, Model, OutputSettings, Settings, Stack, output_rgb, output_xyz,
)
from color_tools.perceptual_grade_reference.output import _TO_RGB


class OutputTests(unittest.TestCase):
    def test_open_stack_and_reset(self):
        rgb = np.array([[-.3, .5, 1.], [-1., -2., 0.], [2000., 900., 600.]])
        grade = Settings(linear={"exposure": 1.})
        for cls in (Stack, BakeStack):
            stack = cls([grade, grade], ["FORWARD", "INVERSE"])
            np.testing.assert_allclose(stack.apply_native(rgb), rgb, atol=1.e-10)
        np.testing.assert_allclose(Model().forward(rgb), rgb, atol=1.e-10)
        np.testing.assert_array_equal(output_rgb(rgb), np.maximum(rgb, 0.))
        np.testing.assert_array_equal(output_rgb(rgb, OutputSettings(False)), rgb)
        np.testing.assert_array_equal(output_xyz(rgb, OutputSettings(False)), rgb)

    def test_all_gamuts_and_per_channel_settings(self):
        rgb = np.array([[1., -.1, .1], [-.1, 1., .1], [.1, -.1, 1.]])
        for gamut, matrix in _TO_RGB.items():
            controls = OutputSettings(gamut=gamut, cyan_limit=1.5, yellow_limit=2.)
            result = output_rgb(rgb, controls)
            self.assertTrue(result[1, 0] > 0.)
            self.assertTrue(result[0, 2] > .1)
            self.assertEqual(result[0, 1], 0.)
            np.testing.assert_array_equal(result.max(axis=-1), np.ones(3))
            xyz = rgb @ np.linalg.inv(matrix).T
            np.testing.assert_allclose(output_xyz(xyz, controls) @ matrix.T, result, atol=2.e-15)

    def test_deficit_endpoints_and_roundoff(self):
        rgb = np.array([[r, 1., 0.] for r in (.5, 0., -.5, -.6)])
        controls = OutputSettings(cyan_threshold=.5, cyan_limit=1.5, roll_off=1.)
        np.testing.assert_allclose(output_rgb(rgb, controls)[:, 0], [.5, 1./6., 0., 0.])
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for power in (.5, 4.):
                controls = OutputSettings(cyan_limit=2., magenta_limit=1.1,
                                          yellow_threshold=1., yellow_limit=2., roll_off=power)
                np.testing.assert_array_equal(output_rgb([1.e-280, -1.e300, -.1], controls),
                                              [1.e-280, 0., 0.])
        for fields in (dict(cyan_limit=.9), dict(roll_off=5.), dict(gamut="bad"),
                       dict(limit_to_gamut=1), dict(yellow_threshold=np.nan)):
            with self.assertRaises(ValueError):
                OutputSettings(**fields)
