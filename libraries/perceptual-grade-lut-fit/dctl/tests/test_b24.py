"""Behavior and independent XYZ parity for the B24 HK previews."""
from collections import Counter
import re
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import ap1_guard
from tests.support import b15_reference as t17, b24_reference as ref, oracle
from tests.support.b15_reference import ui
from tests.support.dctl import LOCALES, body, entry


VARIANT = re.search(r"\bB24-(A|B|C|C2)-T17\b", oracle.source()).group(1)
# Signed blue, blue with all three XYZ components positive, and the public
# fairground sample at (679, 843). No private photograph is needed to run this.
BLUES = np.array([
    [.0515, -.0313, .7002], [.00419, .00321, .11743],
    [.00031, .00015, .13131], [2.29702234, -.165475994, 17.48924255],
], dtype="f4")


def edit(mode, strength=1., knee=.65, density=0.):
    return ui(mode=mode, compression_strength=strength, compression_knee=knee, compression_density=density)


class HKOutputTests(unittest.TestCase):
    def test_standalone_locales_and_slider_bounds(self):
        for locale in LOCALES:
            source = oracle.source(locale)
            self.assertNotIn("#include", source)
            self.assertEqual(body(source), body(oracle.source()))
            self.assertEqual(entry(source), entry(oracle.source()))
            self.assertTrue(entry(source).rstrip().endswith("return make_float3(output.x, output.y, output.z);\n}"))
            rows = oracle.ui(locale)
            self.assertEqual(Counter(r["type"] for r in rows), {
                "DCTLUI_COMBO_BOX": 1, "DCTLUI_SLIDER_FLOAT": 63, "DCTLUI_CHECK_BOX": 2,
            })
            self.assertEqual([r["name"] for r in rows[61:64]],
                             ["ui_compression_strength", "ui_compression_knee", "ui_compression_density"])
            self.assertEqual([rows[63]["min"], rows[63]["max"]], ref.BOUNDS)

    def test_reset_and_open_grade(self):
        xyz = np.vstack([BLUES, [0., -0., 0.], t17.WHITE, -t17.WHITE]).astype("f4")
        for mode in t17.GAMUTS:
            off = edit(mode, strength=0.)
            np.testing.assert_array_equal(oracle.run(xyz, off).view("u4"), xyz.view("u4"))
            for d in (ref.BOUNDS[0] - .001, ref.BOUNDS[1] + .001):
                error = np.tile(t17.REC709 @ [1., 0., 1.], (len(xyz), 1))
                np.testing.assert_allclose(oracle.run(xyz, edit(mode, density=d)), error, rtol=1.e-6)
        for mode in (0, 1):
            settings = t17.mixed() | ui(mode=mode)
            expected = oracle.run(xyz, settings)
            np.testing.assert_array_equal(oracle.run(xyz, settings | edit(mode) | ui(clip_negative=1)), expected)

    def test_blue_recovery(self):
        matrix = ap1_guard.gamut_matrix("ap1")
        ja, c, angle, hk = ref.coordinates(BLUES)
        self.assertTrue(np.all((ja < 0.) & (hk > 0.)))
        recovered = oracle.run(BLUES, edit(2))
        rgb = recovered @ matrix.T
        self.assertGreater(rgb.min(), -1.e-6)
        j2, c2, angle2, hk2 = ref.coordinates(recovered)
        self.assertTrue(np.all((j2 > 0.) & (c2 > 0.) & (c2 < c)))
        positive = np.maximum(BLUES @ matrix.T, 0.) @ np.linalg.inv(matrix).T
        _, _, visible, h_pos = ref.coordinates(positive)
        expected = {"A": hk, "B": hk, "C": np.minimum(hk, h_pos), "C2": h_pos}[VARIANT]
        np.testing.assert_allclose(hk2, expected, rtol=1.e-4)
        np.testing.assert_allclose(angle2, angle if VARIANT == "A" else visible, atol=1.e-4)
        # Verify the sign of Density on the same signed-input path.
        self.assertTrue(np.all(ref.coordinates(oracle.run(BLUES, edit(2, density=-.35)))[3] > hk2))
        self.assertTrue(np.all(ref.coordinates(oracle.run(BLUES, edit(2, density=.35)))[3] < hk2))

    def test_output_uses_post_grade_color_and_preserves_below_knee(self):
        settings = t17.mixed()
        xyz = np.vstack([BLUES, [.12, .02, .4], [.1, .6, .3]]).astype("f4")
        opened = oracle.run(xyz, settings)
        expected = ref.apply(opened, VARIANT, "ap1", .72, .55, 0.)
        actual = oracle.run(xyz, settings | edit(2, .72, .55))
        error = np.max(np.abs(actual - expected), axis=1)
        self.assertTrue(np.all(error <= t17.tolerance(expected)), (opened, actual, expected))
        quiet = t17.polar([10., 75., 400.], .01, [15., 203., 277.]).astype("f4")
        for mode in t17.GAMUTS:
            np.testing.assert_array_equal(oracle.run(quiet, edit(mode)).view("u4"), quiet.view("u4"))

    def test_achromatic_and_no_positive_channel(self):
        xyz = (np.array([-2., -.1, 0., .2, 1., 2048.])[:, None] * t17.WHITE).astype("f4")
        for mode, gamut in t17.GAMUTS.items():
            matrix = ap1_guard.gamut_matrix(gamut)
            negative = np.array([[-.01, -.5, -.03], [-.01, -.02, -1.], [-2., -1., -1.]])
            signed = (negative @ np.linalg.inv(matrix).T).astype("f4")
            for s in (.25, 1.):
                settings = edit(mode, s)
                np.testing.assert_allclose(oracle.run(xyz, settings), xyz, rtol=3.e-6, atol=1.e-9)
                got = oracle.run(signed, settings) @ matrix.T
                self.assertLessEqual(np.max(got), 0.)
                target = (1. - s) * negative + s * negative.max(axis=1, keepdims=True)
                np.testing.assert_allclose(got, target, atol=3.e-6)

    def test_half_power_and_density_against_bisection(self):
        # Include colors with either sign of J_A, the no-signal transition,
        # primary edges, HDR and colors well below the shoulder.
        rng = np.random.default_rng(24)
        rgb = rng.uniform(-.4, 1., (160, 3)) * np.exp2(rng.uniform(-8., 11., (160, 1)))
        rgb = np.vstack([rgb, np.eye(3), [[.1, .11, .09], [-1., .02, .35], [-.02, .03, 1.]]])
        worst = 0.
        for mode, gamut in t17.GAMUTS.items():
            matrix = ap1_guard.gamut_matrix(gamut)
            xyz = np.vstack([BLUES, rgb @ np.linalg.inv(matrix).T]).astype("f4")
            for controls in ((1., .65, 0.), (.72, .55, 0.), (1., .99999, 0.), (.72, .55, -.35), (.72, .55, .35),
                             (1., 0., ref.BOUNDS[0]), (1., .65, ref.BOUNDS[1])):
                with self.subTest(gamut=gamut, controls=controls):
                    actual = oracle.run(xyz, edit(mode, *controls))
                    expected = ref.apply(xyz, VARIANT, gamut, *controls)
                    # XYZ differences include the 64-cell approximation of t
                    # at nonzero Density. At zero Density no inversion is needed.
                    scale = np.max(np.abs(expected), axis=1)
                    error = np.max(np.abs(actual - expected), axis=1)
                    limit = np.maximum(1.e-7, scale * (.001 if controls[2] == 0. else .01))
                    i = np.argmax(error / limit)
                    self.assertLessEqual(error[i], limit[i], (xyz[i], actual[i], expected[i]))
                    worst = max(worst, np.max(error / np.maximum(scale, 1.e-4)))
        print(f"B24-{VARIANT} worst relative XYZ error against offline inversion {worst:.6%}")

    def test_clip_after_output_and_containment(self):
        # Test the RGB cone without a peak ceiling. Only samples with a
        # positive channel can contribute light at full compression.
        rng = np.random.default_rng(124)
        rgb = rng.uniform(-.1, 1., (256, 3))
        rgb = rgb[rgb.max(axis=1) > .1]
        for mode, gamut in t17.GAMUTS.items():
            matrix = ap1_guard.gamut_matrix(gamut)
            xyz = np.vstack([rgb @ np.linalg.inv(matrix).T, BLUES, t17.WHITE * 2048.]).astype("f4")
            for s in (0., .72, 1.):
                settings = edit(mode, s)
                output = oracle.run(xyz, settings) @ matrix.T
                clipped = oracle.run(xyz, settings | ui(clip_negative=1)) @ matrix.T
                np.testing.assert_allclose(clipped, np.maximum(output, 0.), rtol=1.e-5, atol=5.e-6)
                self.assertGreater(clipped[-1].min(), 1024.)
                if s == 1.:
                    self.assertGreaterEqual(np.min(output), -5.e-6)

    def test_continuity_at_zero_achromatic_lightness(self):
        for hue in (201., 267.):
            xyz = t17.polar(np.array([-.001, 0., .001]), 100., hue).astype("f4")
            for strength in (.72, 1.):
                output = oracle.run(xyz, edit(2, strength))
                self.assertGreater(output[1].max(), .01)
                np.testing.assert_allclose(output[0], output[2], atol=1.e-4, rtol=.001)

    def test_mixed_sign_transition(self):
        # Move one component through zero at the gamut boundary, then at
        # the transition from wholly negative RGB to one positive channel.
        for mode, gamut in t17.GAMUTS.items():
            matrix = ap1_guard.gamut_matrix(gamut)
            inverse = np.linalg.inv(matrix).T
            for strength in (.72, 1.):
                settings = edit(mode, strength)
                for green, blue, step in ((.04, .8, 1.e-6), (-.02, .8, 1.e-6), (-.02, -.1, 1.e-8)):
                    values = np.array([[red, green, blue] for red in (-step, 0., step)])
                    result = oracle.run(values @ inverse, settings) @ matrix.T
                    np.testing.assert_allclose(result[0], result[2], atol=2.e-5)
                if VARIANT == "C2":
                    # Vary the lost red all the way through the old peak
                    # guard. Blue and green cannot acquire a new edge.
                    ramp = np.array([[r, .01, .2] for r in (0., -.01, -.1, -.2, -.4)])
                    result = oracle.run(ramp @ inverse, settings) @ matrix.T
                    expected = result[:1] + (1. - strength) * np.minimum(ramp, 0.)
                    np.testing.assert_allclose(result, expected, atol=3.e-6)

    def test_near_boundary_at_density_limits(self):
        # At the narrowest knee even remote outliers finish very near the
        # estimated boundary. Include dim primaries where H² approaches 66C.
        samples = np.array([[-.2, .04, 1.], [.05, .99, -.2], [1., -.15, .18], *np.eye(3)])
        rgb = (samples * np.geomspace(1.e-6, 100., 17)[:, None, None]).reshape(-1, 3)
        for mode, gamut in t17.GAMUTS.items():
            matrix = ap1_guard.gamut_matrix(gamut)
            xyz = (rgb @ np.linalg.inv(matrix).T).astype("f4")
            for d in (*ref.BOUNDS, 0.):
                with self.subTest(gamut=gamut, density=d):
                    actual = oracle.run(xyz, edit(mode, knee=.99999, density=d)) @ matrix.T
                    error = -np.min(actual, axis=1) / np.maximum(1.e-4, np.max(actual, axis=1))
                    i = np.argmax(error)
                    self.assertLess(error[i], 1.e-3, (rgb[i], actual[i]))
