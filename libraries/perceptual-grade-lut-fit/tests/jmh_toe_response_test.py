"""Check sign, deadband and the distinction between initial slope and broader tone motion."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import jmh_toe_response as toe


class ResponseTests(unittest.TestCase):
    def test_direction(self):
        before = np.full(4, .5)
        after = before + [-.05, -.1, .003, .05]
        for direction, intended, opposite in (("deeper", .5, .25), ("lighter", .25, .5)):
            result = toe.response(before, after, direction, .01)
            self.assertEqual(result["intended"], intended)
            self.assertEqual(result["opposite"], opposite)
        with self.assertRaises(ValueError):
            toe.response(before, after[:1], "lighter", .01)

    def test_reversal(self):
        for step in (-.25, .25, -.5, .5):
            fixed = toe.ramp({}, "fixed-input-0.75", step)
            current = toe.ramp({}, "current", step)
            self.assertAlmostEqual(fixed["black_slope_ratio"], 2.**-step)
            self.assertAlmostEqual(fixed["black_slope_ratio"], current["black_slope_ratio"])
            self.assertLess(fixed["delta_ev"]["-14"] * step, 0.)
            self.assertGreater(fixed["delta_ev"]["-6"] * step, 0.)
            self.assertLess(current["delta_ev"]["-6"] * step, 0.)
