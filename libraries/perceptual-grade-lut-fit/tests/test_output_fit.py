"""Compare the fitted RGB limiter and signed bypass with independent NumPy replay."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import ap1_guard, linear, stages


def physical_samples(levels, radii, hue_step):
    hue = np.deg2rad(np.arange(len(levels)) * hue_step)
    return np.column_stack((levels, radii * np.cos(hue), radii * np.sin(hue)))


class OutputFitTests(unittest.TestCase):
    def test_rgb_limit_and_signed_bypass(self):
        levels = np.array([0., -23., 2., 7., 33., 57., 96., 128., 330., 800., 1080., 1120.])
        radii = abs(levels) * np.array([0., 2., 3., .17, 1.5, .7, 3., 1.1, .9, .5, .28, .12])
        physical = physical_samples(levels, radii, 73.)
        opened = stages.reference_output(physical, limit_to_gamut=False)
        for gamut in ("ap1", "rec2020", "rec709"):
            to_rgb = ap1_guard.gamut_matrix(gamut) @ linear.AP1_TO_XYZ_D65
            rgb = opened @ to_rgb.T
            self.assertTrue(np.any(rgb < 0.))
            for limit in (False, True):
                with self.subTest(gamut=gamut, limit=limit):
                    chart = np.asarray(stages.output(physical, limit_to_gamut=limit, gamut=gamut))
                    replay = stages.reference_output(physical, limit_to_gamut=limit, gamut=gamut)
                    np.testing.assert_allclose(chart, replay, rtol=1e-10, atol=1e-10)
                    expected = np.maximum(rgb, 0.) if limit else rgb
                    np.testing.assert_allclose(chart @ to_rgb.T, expected, rtol=1e-10,
                                               atol=1e-12 * np.max(abs(rgb)))

    def test_invalid_output_settings(self):
        for output in (stages.output, stages.reference_output):
            for options in (dict(gamut="unknown"), dict(limit_to_gamut=2)):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    output(np.zeros((1, 3)), **options)

    def test_compression_controls_match_replay(self):
        levels = np.array([7., 33., 57., 96., 128., 330., 800., 1080.])
        radii = abs(levels) * np.array([.8, 1.5, .7, 3., 1.1, .9, .5, .28])
        physical = physical_samples(levels, radii, 53.)
        settings = np.array([.57, .69, .81, 1.65, 1.4, 1.25, 1.7])
        for gamut in ("ap1", "rec2020", "rec709"):
            with self.subTest(gamut=gamut):
                chart = stages.output(physical, settings, gamut=gamut)
                replay = stages.reference_output(physical, settings, gamut=gamut)
                np.testing.assert_allclose(chart, replay, rtol=1e-10, atol=1e-10)
                hard = stages.reference_output(physical, gamut=gamut)
                self.assertGreater(np.max(np.abs(replay - hard)), 1.e-6)
