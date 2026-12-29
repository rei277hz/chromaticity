"""Check both B26 previews against the independent FP64 anchor-study evaluators."""
import os
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import a02_spec, b26_model
from tests.support import oracle
from tests.support.b15_reference import ui
from tests.support.b22_reference import Reference


LAYOUT = {"B26-L00-T17": 0, "B26-L28-T17": 28}[os.environ["MODEL"]]
ref = Reference(b26_layout=LAYOUT)
GRADE = ref.mixed() | (ui(white_contrast=-1.25) if LAYOUT == 28 else {})
PIXELS = np.array([
    [.25, .18, .04], [-.09, -.07, -.04], [-.16, .23, .63], [0., -0., 0.],
    [.00419, .00321, .11743], [15., 24., 51.], [2., 1., .05], [.5, .8, .2],
], dtype="f4")


class B26PreviewTests(unittest.TestCase):
    def assert_xyz_close(self, actual, expected):
        errors = np.max(np.abs(actual.astype("f8") - expected), axis=1) / ref.tolerance(expected)
        i = np.argmax(errors)
        self.assertLessEqual(errors[i], 1., (i, actual[i], expected[i]))

    def compare(self, pixels, settings):
        actual = oracle.run(pixels, settings)
        self.assert_xyz_close(actual, ref.apply(pixels, settings))
        return actual

    def test_landmarks_and_controls_match_study(self):
        knots = ref.DESIGN.locations
        layout = ref.layout
        np.testing.assert_allclose(layout.TONE_J, [*knots[:2], knots[7]], rtol=1.e-12)
        np.testing.assert_allclose(layout.TONING_J, [*knots[2:5], 100., knots[8]], rtol=1.e-12)
        np.testing.assert_allclose(layout.SATURATION, ref.DESIGN.saturation, rtol=1.e-12)
        self.assertEqual((layout.BLACK_ENDPOINT, layout.PIVOT, layout.REGIONAL_PEAK),
                         (knots[6], knots[10], ref.DESIGN.regional_peak))
        limits = [layout.LIMITS[f"input_{key}_ev"] for key in layout.DESTINATIONS]
        np.testing.assert_allclose(np.transpose(limits), ref.DESIGN.ev_limits, atol=1.e-10)
        settings = GRADE | ref.OUTPUT
        controls = b26_model.controls(ref.DESIGN, ref.parameters(settings), "aces")
        actual = controls["grade"] | controls["output"]
        sliders = {row["name"] for row in oracle.ui() if row["type"] == "DCTLUI_SLIDER_FLOAT"}
        self.assertEqual(sliders, {"ui_" + name for name in actual})
        for name, value in actual.items():
            self.assertAlmostEqual(value, np.float32(settings["ui_" + name]), delta=1.e-7)

    def test_signed_hdr_and_output(self):
        for mode in (0, 1, *ref.GAMUTS):
            reset = oracle.run(PIXELS, ui(mode=mode))
            np.testing.assert_array_equal(reset.view("u4"), PIXELS.view("u4"))
        forward = self.compare(PIXELS, GRADE)
        recovered = self.compare(forward, GRADE | ui(mode=1))
        self.assert_xyz_close(recovered, PIXELS)
        for mode in ref.GAMUTS:
            with self.subTest(mode=mode):
                self.compare(PIXELS, GRADE | ref.OUTPUT | ui(mode=mode))

    def test_overlay_matches_edited_tone_in_both_directions(self):
        # With only Tone active, the neutral axis isolates the same J_A transfer as the overlay.
        edit = ui(white_contrast=1.5) if LAYOUT == 28 else ui(input_highlights_ev=.6)
        nits = np.array([12., 57., 105., 173., 203., 245., 280., 355.])
        white = (nits[:, None] / 203.) * ref.WHITE
        black = np.zeros_like(white)
        scale = 1000. / a02_spec.neutral(1000.)
        x = np.rint(scale * a02_spec.neutral(nits)).astype(int)
        for mode in (0, 1):
            settings = edit | ui(mode=mode)
            output = ref.apply(white, settings)[:, 1] * 203.
            y = 1000 - np.rint(scale * a02_spec.neutral(output)).astype(int)
            frame = dict(x=x, y=y, width=1001, height=1001)
            np.testing.assert_array_equal(oracle.run(black, settings, **frame), black)
            stroke = oracle.run(black, settings | ui(tone_curve_overlay=1), **frame)
            self.assertGreater(stroke[:, 1].min(), .7)

    def test_white_contrast(self):
        fields = {item["name"]: item for item in oracle.ui()}
        if LAYOUT == 0:
            self.assertNotIn("ui_white_contrast", fields)
            return
        slider = fields["ui_white_contrast"]
        self.assertEqual([slider[k] for k in ("min", "default", "max", "step")], [-3., 0., 3., .01])
        nits = np.array([95., 165., 203., 260., 515., 1000., 1600., 3200.])
        pixels = ((nits[:, None] / 203.) * ref.WHITE).astype("f4")
        for stops in (-3., -1., 0., 1., 3.):
            with self.subTest(stops=stops):
                edit = ui(white_contrast=stops)
                result = self.compare(pixels, edit)
                self.compare(pixels, edit | ui(mode=1))
                # A White-only edit keeps the reference white, Highlights and linear tail fixed.
                fixed = [2, 5, 6, 7]
                self.assert_xyz_close(result[fixed], pixels[fixed])
                if stops:
                    self.assertLess(stops * (result[1, 1] - pixels[1, 1]), 0.)
                    self.assertGreater(stops * (result[3, 1] - pixels[3, 1]), 0.)
        error = np.tile(ref.REC709 @ [1., 0., 1.], (len(pixels), 1))
        for invalid in (-3.01, 3.01, np.nan):
            np.testing.assert_allclose(oracle.run(pixels, ui(white_contrast=invalid)), error, rtol=1.e-6)
