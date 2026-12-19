"""RGB Output is independent of Grade and Stack preparation."""
import unittest

import numpy as np

from color_tools.kernel import Settings, OutputSettings, prepare, output_rgb, inspect_output_rgb


class OutputTests(unittest.TestCase):
    def test_open_grade_and_final_output(self):
        rgba = np.array([[2000., 900., 600., .25], [-1., -2., -.1, .75],
                         [.5, 1., -.1, .5], [0., 0., 0., 0.]])
        grade = prepare(Settings())
        np.testing.assert_array_equal(grade.forward_rgb(rgba), rgba)
        np.testing.assert_array_equal(output_rgb(rgba), np.maximum(rgba, 0.))
        controls = OutputSettings(limit_to_gamut=False, yellow_limit=1.5)
        np.testing.assert_array_equal(output_rgb(rgba, controls), rgba)
        opened, mapped, affected = inspect_output_rgb(rgba, controls)
        np.testing.assert_array_equal(opened, rgba)
        np.testing.assert_array_equal(affected, [False, True, True, False])
        self.assertGreater(mapped[2, 2], 0.)
        np.testing.assert_array_equal(mapped[:, 3], rgba[:, 3])

    def test_asymmetric_channels_and_extremes(self):
        rng = np.random.default_rng(726)
        rgb = rng.uniform(-1., 1., (2500, 3)) * np.exp2(rng.uniform(-30., 30., (2500, 1)))
        pixels = np.column_stack([rgb, rng.random(len(rgb))])
        for power in (.5, 1.2, 4.):
            settings = OutputSettings(cyan_threshold=.1, magenta_limit=1.5, cyan_limit=2.,
                                      yellow_threshold=1., yellow_limit=2., roll_off=power)
            result = output_rgb(pixels, settings)
            self.assertTrue((result[:, :3] >= np.maximum(rgb, 0.)).all())
            np.testing.assert_array_equal(result[:, 2], np.maximum(rgb[:, 2], 0.))
            np.testing.assert_array_equal(result[:, :3].max(axis=1), np.maximum(rgb.max(axis=1), 0.))
