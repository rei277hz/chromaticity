"""Compare fixed-shoulder float32 pixels with the signed T17 chart and B22 JAX Output."""
import os
import unittest

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    ap1_guard, b16_capacity, b22_capacity, b22_model, b22_spec, chart, linear,
)
from tests.support import b15_reference as t17, oracle
from tests.support.b15_reference import ui
from tests.support.b22_reference import Reference


ref = Reference(rounded=os.environ["MODEL"] == "B25-T17")
COMPRESS = jax.jit(b22_capacity.compress, static_argnames=("gamut",))
PIXELS = np.array([
    [.25, .18, .04], [-.09, -.07, -.04], [-.16, .23, .63], [0., -0., 0.],
    [1.e-6, 2.e-6, 5.e-6], [15., 24., 51.], [2., 1., .05],
], dtype=np.float32)


class B22NumericalTests(unittest.TestCase):
    def assert_xyz_close(self, actual, expected, inputs):
        self.assertTrue(np.isfinite(actual).all() and np.isfinite(expected).all())
        ratio = np.max(np.abs(actual.astype("f8") - expected), axis=-1) / ref.tolerance(expected)
        i = int(np.argmax(ratio))
        self.assertLessEqual(ratio[i], 1., (inputs[i], actual[i], expected[i]))
        return ratio[i]

    def test_full_grade_agrees_with_fitter(self):
        # Exercise all open Grade controls followed by the B22 AP1 stage in one operation.
        settings = ref.mixed() | ref.OUTPUT | ui(mode=2, compression_density=-.193)
        controls = b22_model.controls(ref.DESIGN, ref.parameters(settings), "aces")
        advertised = controls["grade"] | controls["output"]
        self.assertEqual(len(controls["grade"]), 60)
        self.assertEqual(set(controls["output"]), {"compression_strength", "compression_knee", "compression_density"})
        for name, value in advertised.items():
            self.assertAlmostEqual(value, np.float32(settings["ui_" + name]), delta=1.e-7)
        self.assert_xyz_close(oracle.run(PIXELS, settings), ref.apply(PIXELS, settings), PIXELS)

    def test_frozen_landmarks(self):
        layout = ref.layout
        np.testing.assert_allclose(list(layout.DESTINATIONS.values()), ref.DESIGN.reset[9:12], rtol=1.e-10)
        np.testing.assert_allclose(layout.SATURATION, ref.DESIGN.saturation, rtol=1.e-12)
        if os.environ["MODEL"] == "B25-T17":
            self.assertEqual(layout.REGIONAL_PEAK, ref.DESIGN.regional_peak)
        # Sample the neutral knots, their signed extensions and chromatic
        # rays around the Toning, Black Level and regional boundaries.
        anchors = np.r_[layout.TONE_J, layout.TONING_J, layout.BLACK_ENDPOINT, layout.REGIONAL_PEAK]
        samples = np.r_[anchors, -anchors, np.linspace(1., layout.REGIONAL_PEAK, 50)]
        xyz = t17.polar(samples[:, None], [0., 8., 42.], [0., 45., 210.]).astype("f4")
        edits = (
            ui(merged_black_level=layout.MAX_BLACK),
            ui(shadow_saturation=1.5, highlight_saturation=-1.5, saturation_contrast=1.55),
            ref.mixed(),
        )
        for edit in edits:
            for mode in (0, 1):
                settings = edit | ui(mode=mode)
                self.assert_xyz_close(oracle.run(xyz, settings), ref.apply(xyz, settings), xyz)

    def test_signed_density_rays_against_fitter(self):
        j = np.array([-1500., -120., -20., .01, 12., 75., 110., 500., 1600.])[:, None, None]
        hue = np.array([32., 118., 138., 255., 269., 359.])[:, None]
        ratios = np.array([.15, .55, .65, .8, .9999, 1., 1.0001, 1.5, 3., 20.])
        worst_full = worst_output = 0.
        for mode, gamut in ref.GAMUTS.items():
            b = b16_capacity.capacity(hue, j, gamut)
            xyz = t17.polar(j, ratios*b, hue).astype("f4")
            points = chart.reference_enter(xyz @ linear.XYZ_D65_TO_AP1.T)
            # At millions of linear units, cancellation in the signed CAT16
            # transform can dominate the shoulder error. Also compare Output
            # in isolation on every ray using the exact FP32 chart inputs.
            entered = oracle.run(xyz, enter_only=True)
            for knee, strength, density in (
                (.65, .6, 0.), (.55, .72, -.35), (.55, .72, .35),
                (.45, .95, -.213), (.65, .3, .157),
                (0., 1., b22_spec.DENSITY_MIN), (.65, .25, b22_spec.DENSITY_MAX),
                (b22_spec.KNEE_MAX, 1., b22_spec.DENSITY_MIN),
            ):
                with self.subTest(gamut=gamut, knee=knee, strength=strength, density=density):
                    settings = ui(mode=mode, compression_strength=strength, compression_knee=knee,
                                  compression_density=density)
                    sliders = [float(np.float32(v)) for v in (knee, density, strength)]
                    actual = oracle.run(xyz, settings)
                    expected = t17._xyz(np.asarray(COMPRESS(points, *sliders, gamut=gamut)))
                    worst_full = max(worst_full, self.assert_xyz_close(actual, expected, xyz))
                    isolated = t17._xyz(np.asarray(COMPRESS(entered, *sliders, gamut=gamut)))
                    worst_output = max(worst_output, self.assert_xyz_close(actual, isolated, xyz))
        print(f"Signed rays, worst fraction of tolerance, full {worst_full:.5%}, Output {worst_output:.5%}")

    def test_half_power_matches_original_pivot_reset(self):
        # Use the original Shape 0 expression on both sides of the gamut boundary.
        ratio = np.array([.1, .35, .8, 1., 1.4, 9.])
        knee = .55
        x = np.maximum(0., ratio-knee)/(1.-knee)
        y = x/(1.+2.*np.sqrt(x)+x)
        target = np.where(ratio > knee, knee + (1.-knee)*y, ratio)
        for mode, gamut in ref.GAMUTS.items():
            b = b16_capacity.capacity(32., 75., gamut)
            pixels = t17.polar(75., ratio*b, 32.).astype("f4")
            settings = ui(mode=mode, compression_knee=knee, compression_strength=1.)
            result = oracle.run(pixels, settings)
            self.assert_xyz_close(result, t17.polar(75., b*target, 32.), pixels)
            np.testing.assert_array_equal(result[:2].view("u4"), pixels[:2].view("u4"))

    def test_bypass_and_invalid_output_controls(self):
        error = np.tile(ref.REC709 @ [1., 0., 1.], (len(PIXELS), 1))
        invalid = (ui(compression_strength=np.nan), ui(compression_strength=1.01),
                   ui(compression_knee=1.), ui(compression_knee=-.01),
                   ui(compression_density=b22_spec.DENSITY_MIN-.001),
                   ui(compression_density=b22_spec.DENSITY_MAX+.001), ui(clip_negative=2))
        for mode in (0, 1):
            opened = ref.mixed() | ui(mode=mode)
            expected = oracle.run(PIXELS, opened)
            for extra in (*invalid, ref.OUTPUT | ui(clip_negative=1)):
                np.testing.assert_array_equal(oracle.run(PIXELS, opened | extra), expected)
        for mode in ref.GAMUTS:
            off = ref.OUTPUT | ui(mode=mode, compression_strength=0.)
            np.testing.assert_array_equal(oracle.run(PIXELS, off).view("u4"), PIXELS.view("u4"))
            for extra in invalid:
                np.testing.assert_allclose(oracle.run(PIXELS, off | extra), error, rtol=1.e-6)

    def test_clip_follows_compression_and_has_no_peak_ceiling(self):
        xyz = np.vstack([PIXELS, 2048. * ref.WHITE]).astype("f4")
        for mode, gamut in ref.GAMUTS.items():
            matrix = ap1_guard.gamut_matrix(gamut)
            for strength in (0., .25, 1.):
                edit = ref.OUTPUT | ui(mode=mode, compression_strength=strength)
                signed = oracle.run(xyz, edit) @ matrix.T
                clipped = oracle.run(xyz, edit | ui(clip_negative=1)) @ matrix.T
                self.assertLess(np.min(signed), 0.)
                self.assertGreater(np.min(clipped[-1]), 1024.)
                np.testing.assert_allclose(clipped, np.maximum(signed, 0.), rtol=1.e-5, atol=5.e-6)

    def test_tone_overlay_is_optional(self):
        pixels = np.zeros((2, 3), dtype="f4")
        frame = dict(x=[50, 0], y=[50, 0], width=101, height=101)
        np.testing.assert_array_equal(oracle.run(pixels, **frame), pixels)
        overlay = oracle.run(pixels, ui(tone_curve_overlay=1), **frame)
        np.testing.assert_allclose(overlay[0], ref.WHITE, atol=2.e-6)
        np.testing.assert_array_equal(overlay[1], pixels[1])
        invalid = ui(mode=2, compression_knee=1., tone_curve_overlay=1)
        error = np.tile(ref.REC709 @ [1., 0., 1.], (len(pixels), 1))
        np.testing.assert_allclose(oracle.run(pixels, invalid, **frame), error, rtol=1.e-6)
