"""Check the production Tone curve and White Contrast tangent."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import pg014_spec
from tests.support import oracle, reference as ref
from tests.support.reference import ui


GRADE = ref.mixed()
PIXELS = np.array([
    [.25, .18, .04], [-.09, -.07, -.04], [-.16, .23, .63], [0., -0., 0.],
    [.00419, .00321, .11743], [15., 24., 51.], [2., 1., .05], [.5, .8, .2],
], dtype="f4")


class ToneTests(unittest.TestCase):
    def assert_xyz_close(self, actual, expected):
        errors = np.max(np.abs(actual.astype("f8") - expected), axis=1) / ref.tolerance(expected)
        i = np.argmax(errors)
        self.assertLessEqual(errors[i], 1., (i, actual[i], expected[i]))

    def compare(self, pixels, settings):
        actual = oracle.run(pixels, settings)
        self.assert_xyz_close(actual, ref.apply(pixels, settings))
        return actual

    def test_signed_hdr_and_output(self):
        for mode in (0, 1):
            reset = oracle.run(PIXELS, ui(mode=mode))
            np.testing.assert_array_equal(reset.view("u4"), PIXELS.view("u4"))
        forward = self.compare(PIXELS, GRADE)
        recovered = self.compare(forward, GRADE | ui(mode=1))
        self.assert_xyz_close(recovered, PIXELS)
        for mode in ref.GAMUTS:
            with self.subTest(mode=mode):
                compressed = self.compare(PIXELS, ui(mode=mode))
                self.assertGreater(np.max(abs(compressed - PIXELS)), .001)
                explicit = ui(mode=mode, protection=.85, compression_reach=1., compression_density=0.)
                np.testing.assert_array_equal(compressed, oracle.run(PIXELS, explicit))
                self.compare(PIXELS, GRADE | ref.OUTPUT | ui(mode=mode))

    def test_overlay_matches_edited_tone_in_both_directions(self):
        # Neutral pixels isolate the Tone + Black Level transfer plotted in J.
        edit = ui(white_contrast=1.5, toe_lift_ev=1.5, merged_black_level=6.)
        nits = np.array([1., 2., 12., 57., 105., 173., 203., 245., 280., 355.])
        white = (nits[:, None] / 203.) * ref.WHITE
        black = np.zeros_like(white)
        scale = 1000. / pg014_spec.neutral(1000.)
        x = np.rint(scale * np.array(list(map(pg014_spec.neutral, nits)))).astype(int)
        for mode in (0, 1):
            settings = edit | ui(mode=mode)
            output = ref.apply(white, settings)[:, 1] * 203.
            y = 1000 - np.rint(scale * np.array(list(map(pg014_spec.neutral, output)))).astype(int)
            frame = dict(x=x, y=y, width=1001, height=1001)
            self.assert_xyz_close(oracle.run(black, settings, **frame), ref.apply(black, settings))
            stroke = oracle.run(black, settings | ui(tone_curve_overlay=1), **frame)
            self.assertGreater(stroke[:, 1].min(), .7)

    def test_toe_lift_preserves_black_and_midtones(self):
        nits = np.array([0., .003, .02, .1, 1., 6., 18., 36.54, 55., 100., 203., 500.])
        pixels = ((nits[:, None] / 203.) * ref.WHITE).astype("f4")
        for ev in (-2., 2.):
            edit = ui(toe_lift_ev=ev)
            result = self.compare(pixels, edit)
            self.assertTrue(np.all(ev * (result[1:7, 1] - pixels[1:7, 1]) > 0.))
            self.assert_xyz_close(result[7:], pixels[7:])
            np.testing.assert_array_equal(result[0], pixels[0])
            self.assert_xyz_close(self.compare(result, edit | ui(mode=1)), pixels)
            # Raising Toe Lift by an EV halves the input nits at the low knot.
            target = pg014_spec.TONE_NITS[0] / pg014_spec.REFERENCE * ref.WHITE[None, :]
            self.assert_xyz_close(oracle.run(target * np.exp2(-ev), edit), target)
        lo, hi = pg014_spec.LIMITS["toe_lift_ev"]
        self.compare(pixels, ui(toe_lift_ev=lo, input_midtones_ev=1.))
        self.compare(pixels, ui(toe_lift_ev=hi))
        for ev in (lo, hi + .1, np.nan):
            # At minimum Toe Lift, its 50-nit input would exceed reset Midtones.
            np.testing.assert_allclose(oracle.run(pixels[:1], ui(toe_lift_ev=ev))[0],
                                       ref.REC709 @ [1., 0., 1.], rtol=1.e-6)

    def test_signed_zero_lightness_with_nonzero_colorfulness(self):
        points = np.array([[j, 5., -3.] for j in (-1.e-8, -0., 0., 1.e-8)] + [[0., 0., 0.]])
        for ev in (-2., 0., 2.):
            gain = pg014_spec.TONE_J[0] / pg014_spec.neutral(pg014_spec.TONE_NITS[0] * 2.**-ev)
            settings = ui(toe_lift_ev=ev, shadow_saturation=.75)
            moved = oracle.run(points, settings, shadow_only=True)
            np.testing.assert_allclose(moved, points * gain * [1., 2.**.75, 2.**.75], rtol=3.e-6)
            restored = oracle.run(moved, settings | ui(mode=1), shadow_only=True)
            np.testing.assert_allclose(restored, points, rtol=3.e-6)

    def test_white_contrast(self):
        fields = {item["name"]: item for item in oracle.ui()}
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
