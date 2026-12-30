"""Authored Tone controls project only the anchor being edited."""

from dataclasses import replace
import unittest

import numpy as np

from color_tools.kernel import ToneSettings
from color_tools.kernel.prepare import prepare_tone
from color_tools.kernel.tone_ui import TONE_LIMITS, clamp_tone_anchor


class ToneControlTests(unittest.TestCase):
    def test_input_landmark_limits_are_positive_and_strictly_ordered_at_their_minima(self):
        minimum_values = (TONE_LIMITS[0][1], TONE_LIMITS[1][0], TONE_LIMITS[2][0])
        np.testing.assert_allclose(ToneSettings(input_ev=minimum_values).input_nits,
                                   (.00125, .1, 203.6))
        np.testing.assert_allclose(ToneSettings().input_nits, (203. * 2.**-13.25, 36.54, 1000.))
        for index, (low, _) in enumerate(TONE_LIMITS):
            values = list(minimum_values)
            values[index] = low - .001
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    ToneSettings(input_ev=values)

    def test_crossing_next_landmark_projects_inside_the_ordered_range(self):
        ev = (TONE_LIMITS[0][1], TONE_LIMITS[1][0], TONE_LIMITS[2][0])
        projected = clamp_tone_anchor(ev, 0, -100.)
        self.assertLess(projected, ev[0])
        adjusted = (float(np.float32(projected)), *ev[1:])
        curve = prepare_tone(ToneSettings(input_ev=adjusted))
        self.assertGreaterEqual(curve.source[2] - curve.source[1], .001)
        with self.assertRaises(ValueError):
            ToneSettings(input_ev=(projected - .01, *ev[1:]))
        self.assertEqual(ToneSettings(input_ev=adjusted).input_ev, adjusted)

    def test_each_edited_anchor_keeps_a_lightness_gap_without_moving_neighbors(self):
        controls = ToneSettings()
        for index in range(3):
            for value in (-100., 1e7):
                with self.subTest(index=index, value=value):
                    edited = list(controls.input_ev)
                    edited[index] = value
                    clamped = clamp_tone_anchor(edited, index, value)
                    edited[index] = clamped
                    self.assertTrue(all(a == b for offset, (a, b) in enumerate(
                        zip(edited, controls.input_ev)) if offset != index))
                    self.assertGreaterEqual(clamped, TONE_LIMITS[index][0] - 1e-10)
                    self.assertLessEqual(clamped, TONE_LIMITS[index][1] + 1e-10)
                    gaps = np.diff(prepare_tone(ToneSettings(input_ev=edited)).source)
                    self.assertGreaterEqual(float(np.min(gaps)), .001 - 1e-12)

    def test_safe_interior_edit_round_trips(self):
        controls = replace(ToneSettings(), input_ev=(.25, -.5, 1.))
        for index, value in enumerate(controls.input_ev):
            self.assertAlmostEqual(clamp_tone_anchor(controls.input_ev, index, value), value,
                                   delta=1e-9)

    def test_invalid_anchor_inputs_are_rejected(self):
        with self.assertRaises(TypeError):
            clamp_tone_anchor(None, 0, 0.)
        for index in (-1, 4, True):
            with self.assertRaises(ValueError):
                clamp_tone_anchor(ToneSettings().input_ev, index, 0.)
        with self.assertRaises(ValueError):
            clamp_tone_anchor(ToneSettings().input_ev, 0, float("nan"))


if __name__ == "__main__":
    unittest.main()
