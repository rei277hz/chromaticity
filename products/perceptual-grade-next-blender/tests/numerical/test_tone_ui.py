"""Authored Tone controls project only the anchor being edited."""

from dataclasses import replace
import unittest

import numpy as np

from color_tools.kernel import ToneSettings
from color_tools.kernel.prepare import nits_to_j
from color_tools.kernel.tone_ui import TONE_LIMITS, clamp_tone_anchor


class ToneControlTests(unittest.TestCase):
    def test_input_landmark_limits_are_positive_and_strictly_ordered_at_their_minima(self):
        self.assertEqual(TONE_LIMITS, ((.01, 50.), (.1, 202.4), (203.6, 10000.)))
        minimum_values = tuple(low for low, _ in TONE_LIMITS)
        self.assertEqual(ToneSettings(input_nits=minimum_values).input_nits,
                         (.01, .1, 203.6))
        for index, (low, _) in enumerate(TONE_LIMITS):
            values = list(minimum_values)
            values[index] = low - .001
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    ToneSettings(input_nits=values)

    def test_crossing_next_landmark_projects_inside_the_ordered_range(self):
        input_nits = (.01, .1, 203.6)
        projected = clamp_tone_anchor(input_nits, 0, input_nits[1])
        self.assertGreater(projected, input_nits[0])
        self.assertLess(projected, input_nits[1])
        adjusted = (projected, *input_nits[1:])
        self.assertEqual(ToneSettings(input_nits=adjusted).input_nits, adjusted)

    def test_each_edited_anchor_keeps_a_lightness_gap_without_moving_neighbors(self):
        controls = ToneSettings()
        for index in range(3):
            for value in (-100., 1e7):
                with self.subTest(index=index, value=value):
                    edited = list(controls.input_nits)
                    edited[index] = value
                    clamped = clamp_tone_anchor(edited, index, value)
                    edited[index] = clamped
                    self.assertTrue(all(a == b for offset, (a, b) in enumerate(
                        zip(edited, controls.input_nits)) if offset != index))
                    self.assertGreaterEqual(clamped, TONE_LIMITS[index][0] - 1e-10)
                    self.assertLessEqual(clamped, TONE_LIMITS[index][1] + 1e-10)
                    gaps = np.diff(nits_to_j((*edited[:2], 203., edited[2])))
                    self.assertGreaterEqual(float(np.min(gaps)), .001 - 1e-12)

    def test_safe_interior_edit_round_trips(self):
        controls = replace(ToneSettings(), input_nits=(5., 50., 1200.))
        for index, value in enumerate(controls.input_nits):
            self.assertAlmostEqual(clamp_tone_anchor(controls.input_nits, index, value), value,
                                   delta=1e-9)

    def test_invalid_anchor_inputs_are_rejected(self):
        with self.assertRaises(TypeError):
            clamp_tone_anchor(None, 0, 0.)
        for index in (-1, 4, True):
            with self.assertRaises(ValueError):
                clamp_tone_anchor(ToneSettings().input_nits, index, 0.)
        with self.assertRaises(ValueError):
            clamp_tone_anchor(ToneSettings().input_nits, 0, float("nan"))


if __name__ == "__main__":
    unittest.main()
