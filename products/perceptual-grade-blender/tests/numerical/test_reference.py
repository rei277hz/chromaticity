"""Independent boundary, invariant and inverse checks for the PG 0.1 stages."""
import unittest

import numpy as np

from color_tools.kernel import pg01_spec, AppearanceSettings, Settings, ToneSettings, prepare, prepare_tone
from color_tools.kernel.prepare import (
    _regional, _saturate, black_level, regional_fade, regional_position, regional_response, saturation_value,
)
from color_tools.kernel.warp6 import brightness


class ReferenceTests(unittest.TestCase):
    def test_tone_exact_landmarks_and_monotone_inverse(self):
        x = np.r_[0., np.geomspace(1.e-12, 1.e8, 8192)]
        for stops in (-3., 0., 3.):
            for contrast in (-3., 0., 3.):
                curve = prepare_tone(ToneSettings(input_ev=(2., -2., -.8), midtone_contrast=stops,
                                                  shadow_contrast=contrast, white_contrast=-stops))
                np.testing.assert_allclose(curve.remap(curve.source * 100.), curve.target * 100.)
                y = curve.remap(x)
                self.assertTrue(np.all(np.diff(y) > 0.))
                np.testing.assert_allclose(curve.inverse(y), x, rtol=1.e-10)
                with self.assertRaises(ValueError):
                    curve.slopes.flags.writeable = True

    def test_tone_preserves_signed_hk_ray(self):
        q = np.array([[0., 0., 0.], [-30., 6., -3.], [0., -8., 1.], [35., 0., 0.], [300., 80., 0.]])
        for contrast in (-3., 0., 3.):
            curve = prepare_tone(ToneSettings(input_ev=(-2., 1., .5), white_contrast=contrast))
            moved = curve.apply(q)
            np.testing.assert_allclose(brightness(moved), curve.remap(brightness(q)))
            np.testing.assert_array_equal(np.sign(moved[:, 0]), np.sign(q[:, 0]))
            np.testing.assert_allclose(curve.apply(moved, inverse=True), q, atol=1.e-10)

    def test_each_contrast_changes_only_its_derivative(self):
        for inputs in ((0., 0., 0.), (-2., 1., .5)):
            neutral = prepare_tone(ToneSettings(input_ev=inputs))
            for index, name in enumerate(('shadow_contrast', 'midtone_contrast', 'white_contrast'), 1):
                curve = prepare_tone(ToneSettings(input_ev=inputs, **{name: 2.}))
                self.assertTrue(curve.active)
                expected = neutral.slopes.copy()
                expected[index] *= 4.
                np.testing.assert_allclose(curve.slopes, expected)
                h = curve.source[index] * 100.
                slope = (curve.remap(h + 1.e-6) - curve.remap(h - 1.e-6)) / 2.e-6
                self.assertAlmostEqual(slope, expected[index], delta=1.e-5)
                self.assertFalse(np.array_equal(curve.remap(np.linspace(0., 200.)),
                                                neutral.remap(np.linspace(0., 200.))))

    def test_black_tangency_and_analytic_inverse(self):
        x = np.linspace(-100., 100., 20001)
        for lift in (0., .5, 10., pg01_spec.MAX_BLACK):
            y = black_level(x, lift)
            self.assertEqual(y[len(y) // 2], lift)
            self.assertGreaterEqual(np.min(np.diff(y) / np.diff(x)), pg01_spec.MIN_SLOPE)
            np.testing.assert_allclose(black_level(y, lift, inverse=True), x, atol=1.e-11)

    def test_saturation_pivot_and_extremes(self):
        pivot = 50. * saturation_value(pg01_spec.PIVOT)
        chart = np.array([[50., 0., pivot], [-50., -pivot, 0.], [0., 0., 0.],
                          [0., 50., 0.], [50., .0001, .0001]])
        for contrast in (.1, 4.):
            for stops in (-3., 3.):
                settings = AppearanceSettings(saturation_contrast=contrast, saturation_stops=stops)
                moved = _saturate(chart, settings, False)
                np.testing.assert_allclose(moved[:2, 1:], chart[:2, 1:] * 2.**stops)
                np.testing.assert_allclose(_saturate(moved, settings, True), chart)

    def test_regional_fade_and_analytic_inverse_including_saturation_rims(self):
        np.testing.assert_allclose(regional_position([0., 100., pg01_spec.REGIONAL_PEAK, 1.e6]),
                                   [0., .8, 1., 1.])
        low, left, center, right, high = pg01_spec.SATURATION
        np.testing.assert_allclose(regional_fade(pg01_spec.SATURATION),
                                   [1., (center - left)/(center - low), 0., (right - center)/(high - center), 1.])
        sat = np.linspace(0., 1., 501)
        for amount in (-1.6, 0., 1.6):
            settings = AppearanceSettings(shadow_saturation=amount, highlight_saturation=-amount)
            for position in (low, left, center, right, high):
                control = amount if position < center else -amount
                denominator = 1. + control * (sat - .5)
                expected = sat + regional_fade(position) * control * sat * (1. - sat) / denominator
                moved = regional_response(position, sat, settings)
                np.testing.assert_allclose(moved, expected)
                self.assertTrue(np.all(np.diff(moved) > 0.))
                recovered = regional_response(position, moved, settings, inverse=True)
                np.testing.assert_allclose(recovered, sat, atol=1.e-13)

    def test_regional_preserves_brightness_and_reverses_global_saturation(self):
        q = np.array([[0., 0., 0.], [0., 200., -4.], [-10., 0., 0.],
                      [2., .02, .04], [-20., 5., 2.], [125., -44., 60.], [-250., 110., 10.]])
        for contrast in (.1, 4.):
            for stops in (-3., 3.):
                settings = AppearanceSettings(contrast, stops, 1.6, -1.6)
                mapped = _regional(q, settings)
                np.testing.assert_array_equal(mapped[:3], q[:3])
                np.testing.assert_allclose(brightness(mapped), brightness(q))
                np.testing.assert_array_equal(np.sign(mapped[:, 0]), np.sign(q[:, 0]))
                np.testing.assert_allclose(_regional(mapped, settings, inverse=True), q, atol=1.e-10)
                grade = prepare(Settings(appearance=settings))
                np.testing.assert_allclose(grade.inverse_chart(grade.forward_chart(q)), q, atol=1.e-10)
