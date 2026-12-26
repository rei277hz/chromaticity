"""Independent boundary, invariant and inverse checks for the A02 stages."""
import unittest

import numpy as np

from color_tools.kernel import a02_spec, AppearanceSettings, Settings, ToneSettings, prepare, prepare_tone
from color_tools.kernel.prepare import _compression, _saturate, black_level, saturation_value
from color_tools.kernel.warp6 import brightness


class ReferenceTests(unittest.TestCase):
    def test_tone_exact_landmarks_and_monotone_inverse(self):
        x = np.r_[0., np.geomspace(1.e-12, 1.e8, 8192)]
        for stops in (-4., 0., 4.):
            for contrast in (-2., 0., 2.):
                curve = prepare_tone(ToneSettings(input_ev=(2., -2., -.8), tone_tangent_stops=stops,
                                                  shadow_contrast=contrast, color_follows_contrast=-1.))
                np.testing.assert_allclose(curve.remap(curve.source * 100.), curve.target * 100.)
                y = curve.remap(x)
                self.assertTrue(np.all(np.diff(y) > 0.))
                np.testing.assert_allclose(curve.inverse(y), x, rtol=1.e-10)
                with self.assertRaises(ValueError):
                    curve.slopes.flags.writeable = True

    def test_squared_follow_keeps_signed_hk_target(self):
        q = np.array([[0., 0., 0.], [-30., 6., -3.], [0., -8., 1.], [35., 0., 0.], [300., 80., 0.]])
        for follow in (-1., 0., 1.):
            curve = prepare_tone(ToneSettings(input_ev=(-2., 1., .5), color_follows_contrast=follow))
            moved = curve.apply(q)
            np.testing.assert_allclose(brightness(moved), curve.remap(brightness(q)))
            np.testing.assert_array_equal(np.sign(moved[:, 0]), np.sign(q[:, 0]))
            np.testing.assert_allclose(curve.apply(moved, inverse=True), q, atol=1.e-10)

    def test_follow_amount_matches_saturation_change_at_output_brightness(self):
        samples = np.linspace(0., 300., 513)
        neutral = prepare_tone(ToneSettings(tone_tangent_stops=4., color_follows_contrast=1.))
        np.testing.assert_array_equal(neutral.follow_amount(samples), 0.)
        for follow in (-1., 0., .6, 1.):
            curve = prepare_tone(ToneSettings(input_ev=(-2., 1., .5), shadow_contrast=1.,
                                              color_follows_contrast=follow))
            amount = curve.follow_amount(samples)
            self.assertEqual(amount[0], 0.)
            self.assertLess(amount.min(), 0.)
            self.assertGreater(amount.max(), 0.)
            self.assertLess(np.abs(amount).max(), 1.)
            j = samples[1:]
            points = np.column_stack((j, .3*j, -.4*j))
            moved = curve.apply(points)
            actual = np.hypot(moved[:, 1], moved[:, 2]) / moved[:, 0]
            expected = .5 * np.exp2(follow * curve.follow_amount(brightness(moved)))
            np.testing.assert_allclose(actual, expected, rtol=1.e-11)

    def test_black_tangency_and_analytic_inverse(self):
        x = np.linspace(-100., 100., 20001)
        for lift in (0., .5, 10., a02_spec.MAX_BLACK):
            y = black_level(x, lift)
            self.assertEqual(y[len(y) // 2], lift)
            self.assertGreaterEqual(np.min(np.diff(y) / np.diff(x)), a02_spec.MIN_SLOPE)
            np.testing.assert_allclose(black_level(y, lift, inverse=True), x, atol=1.e-11)

    def test_saturation_pivot_and_extremes(self):
        pivot = 50. * saturation_value(a02_spec.PIVOT)
        chart = np.array([[50., 0., pivot], [-50., -pivot, 0.], [0., 0., 0.],
                          [0., 50., 0.], [50., .0001, .0001]])
        for contrast in (.1, 4.):
            for stops in (-2., 2.):
                settings = AppearanceSettings(saturation_contrast=contrast, saturation_stops=stops)
                moved = _saturate(chart, settings, False)
                np.testing.assert_allclose(moved[:2, 1:], chart[:2, 1:] * 2.**stops)
                np.testing.assert_allclose(_saturate(moved, settings, True), chart)

    def test_signed_compression_at_transition(self):
        j = np.array([-300., -80., -.1, 0., .1, 79.99, 80., 80.01, 300.])
        q = np.column_stack((j, np.full_like(j, 200.), j * .1))
        for slope in (-1., 0., 1.):
            settings = AppearanceSettings(sqrt_chroma_compression_strength=2.,
                                          saturation_knee=.5, compression_slope=slope)
            mapped = _compression(q, settings)
            np.testing.assert_array_equal(np.sign(mapped[:, 0]), np.sign(j))
            np.testing.assert_allclose(_compression(mapped, settings, inverse=True), q, atol=1.e-10)
        grade = prepare(Settings(appearance=settings))
        with self.assertRaisesRegex(ValueError, 'outside the inverse shoulder'):
            grade.inverse_chart(q)
        self.assertFalse(np.isfinite(grade.inverse_chart(q, strict=False)).all())
