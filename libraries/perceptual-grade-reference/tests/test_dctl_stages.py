"""Independent equations and inverse checks for Tone, Adaptance and Appearance."""

import unittest

import numpy as np

from color_tools.color_core.scaled import Scalar
from color_tools.perceptual_grade_reference.dctl_stages import (
    AdaptanceSettings,
    AdaptanceStage,
    AppearanceSettings,
    AppearanceStage,
    ToneStage,
    ToneStageSettings,
)
from color_tools.perceptual_grade_reference.responses import State, signed_hk


def _state(ja, ab):
    ja = np.asarray(ja, dtype=np.float64)
    ab = np.asarray(ab, dtype=np.float64)
    chroma = np.hypot(ab[..., 0], ab[..., 1])
    q = np.concatenate((signed_hk(ja, chroma)[..., None], ab), axis=-1)
    return State(q, ja * np.abs(ja))


class DctlToneStageTests(unittest.TestCase):
    def test_tone_landmark_minima(self):
        minima = (.01, .1, 203.6)
        settings = ToneStageSettings(input_nits=minima)
        stage = ToneStage(settings)
        heights = np.array([0., .1, 1., 10., 100.])
        mapped = stage.remap(heights)
        self.assertEqual(mapped[0], 0.)
        self.assertTrue(np.all(np.diff(mapped) > 0.))
        np.testing.assert_allclose(stage.inverse(mapped), heights, atol=1.e-12)
        for index, minimum in enumerate(minima):
            nits = list(minima)
            nits[index] = np.nextafter(minimum, 0.)
            with self.subTest(index=index), self.assertRaises(ValueError):
                ToneStageSettings(input_nits=nits)

    def test_tone_rejects_unordered_and_out_of_range_landmarks(self):
        for nits in ((2., 2., 1000.), (2., 203., 1000.), (2., 20., 203.), (2., 20., 10001.)):
            with self.subTest(nits=nits), self.assertRaises(ValueError):
                ToneStageSettings(input_nits=nits)


class DctlAdaptanceStageTests(unittest.TestCase):
    def setUp(self):
        target = (18.0, -12.0)
        settings = AdaptanceSettings(targets=(target,) * 4)
        self.stage = AdaptanceStage(settings, ToneStage())
        self.target = np.asarray(target)

    def test_forward_translates_signed_tones_at_every_saturation(self):
        points = np.array([
            [0.0, 0.0],
            [-18.0, 12.0],
            [4.0, -7.0],
            [-5.0, -9.0],
            [0.1, 0.2],
        ])
        for height in (-100.0, 100.0):
            state = _state(np.full(len(points), height), points)
            result = self.stage.apply_state(state)
            np.testing.assert_allclose(result.q[:, 1:], points + self.target, rtol=2e-14, atol=2e-14)
            np.testing.assert_array_equal(result.energy, state.energy)
            np.testing.assert_array_equal(result.q[0, 1:], self.target)
            np.testing.assert_array_equal(result.q[1, 1:], 0.0)

            restored = self.stage.apply_state(result, inverse=True)
            np.testing.assert_allclose(restored.q[:, 1:], points, rtol=2e-13, atol=3e-13)

    def test_black_ramp_and_highlight_plateau_for_weak_and_strong_tints(self):
        points = np.array([[0., 0.], [20., 40.], [-55., 25.], [300., -10.]])
        for tint in (1.e-5, 100.):
            settings = AdaptanceSettings(targets=((tint, -tint),) * 4)
            stage = AdaptanceStage(settings, ToneStage())
            source = _state([0., 0., -stage.anchors[0] / 2., 2. * stage.anchors[-1]], points)
            result = stage.apply_state(source)
            expected = points + np.outer([0., 0., .5, 1.], [tint, -tint])
            np.testing.assert_allclose(result.q[:, 1:], expected, atol=2e-13)
            restored = stage.apply_state(result, inverse=True)
            np.testing.assert_allclose(restored.q, source.q, atol=2e-12, rtol=2e-13)

    def test_scaled_forward_and_inverse_match_at_extended_exponents(self):
        for exponent in (-1800, 0, 1800):
            ja = Scalar(100.0, exponent)
            a, b = Scalar(4.0, exponent), Scalar(-7.0, exponent)
            q = [signed_hk(ja, (a * a + b * b) ** 0.5), a, b]
            forward, mapped_ja, _ = self.stage.scaled_apply(q, ja, ja * abs(ja))
            inverse, restored_ja, _ = self.stage.scaled_apply(
                forward, mapped_ja, mapped_ja * abs(mapped_ja), inverse=True)
            self.assertEqual(mapped_ja, ja)
            self.assertEqual(restored_ja, ja)
            for actual, expected in zip(inverse, q):
                self.assertLess(abs(float(actual / expected - 1.0)), 2e-12)

    def test_target_is_interpolated_between_tone_anchors(self):
        targets = ((2.0, 1.0), (10.0, -5.0), (20.0, 7.0), (-4.0, 3.0))
        stage = AdaptanceStage(AdaptanceSettings(targets=targets), ToneStage())
        left, right = stage.anchors[1:3]
        height = 0.5 * (left + right)
        expected_target = 0.5 * (np.asarray(targets[1]) + np.asarray(targets[2]))
        for signed_height in (-height, height):
            state = _state(signed_height, [0.0, 0.0])
            result = stage.apply_state(state)
            np.testing.assert_allclose(result.q[1:], expected_target, rtol=2e-14, atol=2e-14)
            restored = stage.apply_state(result, inverse=True)
            np.testing.assert_allclose(restored.q[1:], 0.0, atol=2e-13)


class DctlAppearanceStageTests(unittest.TestCase):
    def test_compressed_knee_and_signed_slope(self):
        knee = (34.09902169100728 / 75.) * .65 / np.sqrt(1. - .65**2)
        ja = np.array([80., -80., 80., -80.])
        c = np.array([0., 15., 80. * knee, 80.])
        source = _state(ja, c[:, None] * [.8, -.6])
        for slope in (-.3, 0., .3):
            stage = AppearanceStage(AppearanceSettings(
                chroma_compression_strength=2., compression_slope=slope))
            result = stage.apply_state(source)
            start = knee * (abs(ja) - slope * c) / (1. - slope * knee)
            excess = np.maximum(c - start, 0.)
            mapped = np.minimum(start, c) + excess / (1. + excess / 50.)
            expected = _state(np.sign(ja) * (80. + slope * (mapped - c)), mapped[:, None] * [.8, -.6])
            np.testing.assert_allclose(result.q, expected.q, atol=1.e-12)
            np.testing.assert_allclose(result.energy, expected.energy, atol=1.e-12)

    def test_fixed_shadow_join_and_uncapped_highlights(self):
        # With knee zero, strength 1 halves C=100. A slope of -0.5
        # therefore moves the lightness axis forward by 25.
        stage = AppearanceStage(AppearanceSettings(
            chroma_compression_strength=1., saturation_knee=0., compression_slope=-.5))
        levels = np.array([0., 30., 3600. / 85., 60., 1080., 1200.])
        expected = np.array([0., 3600. / 95., 60., 85., 1105., 1225.])
        for sign in (-1., 1.):
            source = _state(sign * levels, np.tile([60., -80.], (len(levels), 1)))
            result = stage.apply_state(source)
            np.testing.assert_allclose(result.ja, sign * expected, atol=1.e-12)
            np.testing.assert_allclose(result.q[:, 1:], source.q[:, 1:] * .5, atol=1.e-12)
            np.testing.assert_allclose(stage.inverse_state(result).q, source.q, atol=1.e-12)

        # Probe both the incoming and outgoing joins from either side.
        for level, derivative in ((60., 1.), (3600. / 85., (85. / 60.)**2)):
            step = 1.e-5
            source = _state(level + step * np.arange(-1, 2), np.tile([100., 0.], (3, 1)))
            np.testing.assert_allclose(np.diff(stage.apply_state(source).ja) / step,
                                       derivative, atol=2.e-6)

    def test_rational_round_trip_across_shadows_and_scaled_paths(self):
        ja = np.array([0., 1., -10., 30., -175., 300., 1094., -1200.])
        c = 20. + .7 * abs(ja)
        source = _state(ja, c[:, None] * [.6, .8])
        for slope in (-.5, .5):
            stage = AppearanceStage(AppearanceSettings(
                saturation_contrast=1.1, shadow_chroma=.4, highlight_chroma=-.3,
                chroma_compression_strength=.3, compression_slope=slope))
            result = stage.apply_state(source)
            self.assertEqual(result.ja[0], 0.)
            self.assertGreater(slope * (abs(ja[-1]) - abs(result.ja[-1])), 0.)
            restored = stage.inverse_state(result)
            np.testing.assert_allclose(restored.q, source.q, atol=2.e-10)
            np.testing.assert_allclose(restored.ja, ja, atol=2.e-10)
            for index, row in enumerate(source.q):
                value, level = stage.scaled_apply(list(map(Scalar, row)), Scalar(ja[index]))
                np.testing.assert_allclose(list(map(float, value)), result.q[index], atol=1.e-10)
                recovered, original = stage.scaled_inverse(value, level)
                np.testing.assert_allclose(list(map(float, recovered)), row, atol=2.e-10)
                self.assertAlmostEqual(float(original), ja[index], places=9)

    def test_shoulder_invalid_settings_and_inverse_domain(self):
        for invalid in (dict(saturation_knee=.951), dict(saturation_knee=.95, compression_slope=-.66),
                        dict(compression_slope=1.01), dict(chroma_compression_strength=-.1)):
            with self.assertRaises(ValueError):
                AppearanceSettings(**invalid)
        stage = AppearanceStage(AppearanceSettings(chroma_compression_strength=2., saturation_knee=0.))
        with self.assertRaises(ValueError):
            stage.inverse_state(_state(0., [50., 0.]))

    def test_tonal_stops_use_saturation_knee_and_invert_for_both_signs(self):
        knee_ratio = 35.0 / (75.0 * 9.0)
        for amount, magnitude, settings_name in ((-4.0, 10.0, "shadow_chroma"),
                                                 (4.0, 100.0, "highlight_chroma")):
            settings = AppearanceSettings(tone_crossover_width=0.25, **{settings_name: amount})
            stage = AppearanceStage(settings)
            chroma = magnitude * knee_ratio
            for height in (-magnitude, magnitude):
                source = _state(height, [chroma, 0.0])
                result = stage.apply_state(source)
                np.testing.assert_allclose(result.q[1], chroma * np.exp2(amount / 2.0),
                                           rtol=2e-14, atol=2e-14)
                restored = stage.inverse_state(result)
                np.testing.assert_allclose(restored.q, source.q, rtol=2e-13, atol=2e-13)

    def test_crossover_and_width_control_the_tonal_stop_weight(self):
        height = 100.0
        crossover = 45.0
        settings = AppearanceSettings(highlight_chroma=2.0,
                                      tone_crossover=crossover / 100.0,
                                      tone_crossover_width=2.0)
        stage = AppearanceStage(settings)
        source = _state(height, [20.0, 0.0])
        result = stage.apply_state(source)
        offset = (height / crossover - 1.0) / settings.tone_crossover_width
        weight = offset * offset * (3.0 - 2.0 * offset)
        saturation_weight = 20.0 / (20.0 + 35.0 * height / 675.0)
        expected = 20.0 * np.exp2(settings.highlight_chroma * weight * saturation_weight)
        self.assertAlmostEqual(result.q[1], expected, places=13)
        restored = stage.inverse_state(result)
        np.testing.assert_allclose(restored.q, source.q, rtol=2e-13, atol=2e-13)

        at_crossover = _state(crossover, [20.0, 0.0])
        np.testing.assert_array_equal(stage.apply_state(at_crossover).q, at_crossover.q)

    def test_contrast_and_tonal_controls_invert_in_float_and_scaled_paths(self):
        settings = AppearanceSettings(
            saturation_contrast=0.65,
            saturation_pivot=0.37,
            shadow_chroma=1.25,
            highlight_chroma=-1.5,
            tone_crossover=0.62,
            tone_crossover_width=0.7,
        )
        stage = AppearanceStage(settings)
        source = _state(np.array([-135.0, 135.0, -28.0, 28.0]),
                        np.array([[2.0, -1.0], [2.0, -1.0],
                                  [14.0, 7.0], [14.0, 7.0]]))
        result = stage.apply_state(source)
        restored = stage.inverse_state(result)
        np.testing.assert_allclose(restored.q, source.q, rtol=2e-12, atol=2e-12)

        for exponent in (-1800, 0, 1800):
            ja = Scalar(135.0, exponent)
            a, b = Scalar(14.0, exponent), Scalar(7.0, exponent)
            q = [signed_hk(ja, (a * a + b * b) ** 0.5), a, b]
            forward, mapped_ja = stage.scaled_apply(q, ja)
            inverse, restored_ja = stage.scaled_inverse(forward, mapped_ja)
            self.assertEqual(mapped_ja, ja)
            self.assertEqual(restored_ja, ja)
            for actual, expected in zip(inverse, q):
                self.assertLess(abs(float(actual / expected - 1.0)), 3e-12)


if __name__ == "__main__":
    unittest.main()
