"""Independent boundary, invariant and inverse checks for the PG 0.1 stages."""
import unittest

import numpy as np

from color_tools.kernel import pg01_spec, AppearanceSettings, Settings, ToneSettings, prepare, prepare_tone
from color_tools.kernel.prepare import (
    _regional, _saturate, black_level, regional_fade, regional_gain, regional_position,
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
        pivot = 50. * pg01_spec.SATURATION_PIVOT
        chart = np.array([[50., 0., pivot], [-50., -pivot, 0.], [0., 0., 0.],
                          [0., 50., 0.], [50., .0001, .0001]])
        for contrast in (.1, 4.):
            for stops in (-3., 3.):
                settings = AppearanceSettings(saturation_contrast=contrast, saturation_stops=stops)
                moved = _saturate(chart, settings, False)
                np.testing.assert_allclose(moved[:2, 1:], chart[:2, 1:] * 2.**stops)
                np.testing.assert_allclose(_saturate(moved, settings, True), chart)

    def test_regional_fade_and_reciprocal_stop_gain(self):
        np.testing.assert_allclose(regional_position([0., 100., pg01_spec.REGIONAL_PEAK, 1.e6]),
                                   [0., .8, 1., 1.])
        low, left, center, right, high = pg01_spec.SATURATION
        np.testing.assert_allclose(regional_fade(pg01_spec.SATURATION),
                                   [1., (center - left)/(center - low), 0., (right - center)/(high - center), 1.])
        for amount in (-2., -1., 0., 1., 2.):
            settings = AppearanceSettings(shadow_saturation=amount, highlight_saturation=-amount)
            for position in (low, left, center, right, high):
                control = amount if position < center else -amount
                gain = regional_gain(position, settings)
                self.assertAlmostEqual(gain, 2.**(regional_fade(position) * control))
                self.assertAlmostEqual(regional_gain(position, settings, inverse=True) * gain, 1.)

    def test_regional_gain_is_independent_of_global_saturation(self):
        q = np.array([[0., 0., 0.], [0., 200., -4.], [-10., 0., 0.],
                      [2., .02, .04], [-20., 5., 2.], [125., -44., 60.], [-250., 110., 10.]])
        expected = _regional(q, AppearanceSettings(shadow_saturation=2., highlight_saturation=-2.))
        for contrast in (.1, 4.):
            for stops in (-3., 3.):
                settings = AppearanceSettings(contrast, stops, 2., -2.)
                mapped = _regional(q, settings)
                np.testing.assert_array_equal(mapped, expected)
                raw = np.linalg.norm(q[3:, 1:], axis=1) / np.abs(q[3:, 0])
                moved = np.linalg.norm(mapped[3:, 1:], axis=1) / np.abs(mapped[3:, 0])
                gains = regional_gain(regional_position(brightness(q[3:])), settings)
                np.testing.assert_allclose(moved, raw * gains, rtol=1.e-12)
                np.testing.assert_array_equal(mapped[:3], q[:3])
                np.testing.assert_allclose(brightness(mapped), brightness(q))
                np.testing.assert_array_equal(np.sign(mapped[:, 0]), np.sign(q[:, 0]))
                np.testing.assert_allclose(_regional(mapped, settings, inverse=True), q, atol=1.e-10)
                grade = prepare(Settings(appearance=settings))
                np.testing.assert_allclose(grade.inverse_chart(grade.forward_chart(q)), q, atol=1.e-10)
