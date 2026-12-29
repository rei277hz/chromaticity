"""Compare the C2 preview with its differentiable T17 fit model."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import ap1_guard, b24_model
from tests.support import c2_reference as ref, oracle
from tests.support.b15_reference import ui


class PreviewC2Tests(unittest.TestCase):
    def test_fitter_and_dctl_agree_in_all_gamuts(self):
        # Include mixed-sign HDR, the documented blue dropouts, neutrals and
        # primaries. Compare the same 64-cell interpolation on both sides.
        rng = np.random.default_rng(2402)
        rgb = rng.uniform(-.4, 1., (240, 3)) * np.exp2(rng.uniform(-8., 11., (240, 1)))
        samples = np.vstack([rgb, np.eye(3), np.zeros(3), -np.eye(3)])
        blue = [[.00419, .00321, .11743], [2.29702234, -.165475994, 17.48924255]]
        for mode, gamut in ref.GAMUTS.items():
            xyz = np.vstack([samples @ np.linalg.inv(ap1_guard.gamut_matrix(gamut)).T, blue]).astype("f4")
            for grade, strength, knee, density in (
                ({}, 1., .65, 0.), ({}, 1., 0., b24_model.DENSITY_MIN),
                ({}, .58, b24_model.KNEE_MAX, b24_model.DENSITY_MAX),
                (ref.mixed(), .72, .55, .35),
            ):
                with self.subTest(mode=mode, density=density):
                    settings = grade | ui(mode=mode, compression_strength=strength, compression_knee=knee,
                                          compression_density=density)
                    actual = oracle.run(xyz, settings)
                    expected = ref.apply(xyz, settings)
                    error = np.max(np.abs(actual - expected), axis=1)
                    ratio = error / ref.tolerance(expected)
                    i = np.argmax(ratio)
                    self.assertLessEqual(ratio[i], 1., (xyz[i], actual[i], expected[i]))

    def test_fitted_controls_map_to_the_preview(self):
        settings = ref.mixed() | ref.OUTPUT
        controls = b24_model.controls(ref.DESIGN, ref.parameters(settings), "aces")
        advertised = controls["grade"] | controls["output"]
        sliders = [c["name"] for c in oracle.ui() if c["type"] == "DCTLUI_SLIDER_FLOAT"]
        self.assertEqual(set(sliders), {"ui_" + name for name in advertised})
        for name, value in advertised.items():
            self.assertAlmostEqual(value, np.float32(settings["ui_" + name]), delta=1.e-7)

    def test_invalid_output_controls_and_overlay(self):
        pixels = np.zeros((2, 3), dtype="f4")
        frame = dict(x=[50, 0], y=[50, 0], width=101, height=101)
        overlay = oracle.run(pixels, ui(tone_curve_overlay=1), **frame)
        np.testing.assert_allclose(overlay[0], ref.WHITE, atol=2.e-6)
        np.testing.assert_array_equal(overlay[1], pixels[1])
        error = np.tile(ref.REC709 @ [1., 0., 1.], (len(pixels), 1))
        for invalid in (ui(compression_strength=np.nan), ui(compression_strength=1.01),
                        ui(compression_knee=1.), ui(compression_knee=-.01), ui(clip_negative=2)):
            for mode in (0, 1):
                np.testing.assert_array_equal(oracle.run(pixels, invalid | ui(mode=mode)), pixels)
            for mode in ref.GAMUTS:
                settings = invalid | ui(mode=mode, tone_curve_overlay=1)
                np.testing.assert_allclose(oracle.run(pixels, settings, **frame), error, rtol=1.e-6)
