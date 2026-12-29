"""Single-bowed halves and neutral intervals on actual B05 saturation guides."""
from dataclasses import replace
import json
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b02_replay, b03_replay, b04_model, b04_replay, b05_model, b05_replay as replay,
    control_appearance as appearance,
)


class ReplayTests(TestCase):
    def test_nonempty_neutral_band_matches_global_saturation_on_signed_rays(self):
        levels = (.02, .31, .32, .74, .97, .98)
        for geometry in b05_model.RAMPS:
            d = b05_model.Design(12, response=7, geometry=geometry, saturation=levels)
            theta = d.reset.copy()
            theta[appearance.CONTRAST], theta[appearance.PIVOT] = 2.31, -.47
            theta[appearance.FOLLOW], theta[-2] = .84, -.72
            data = replay.curves(d, theta)
            check = replay.profile_check(d, data)
            self.assertTrue(check["passed"], check)
            self.assertLess(check["pixel_error"], 1.e-11)
            self.assertLess(check["max_curvature_jump"], 1.e-6)
            self.assertLess(check["max_neutral_error"], 1.e-11)
            self.assertEqual(check["inflection_v"], [.31, .97])
            self.assertEqual(check["inflection_span"], [.32, .74])
            self.assertEqual(sum(check["tone_inflections"]), 2)
            self.assertNotEqual(data["global_guides"], [.25, .5, .75])
            json.dumps(check, allow_nan=False)
            # A flat contour at a shifted value must also fail.
            data["global_guides"][1] += .01
            self.assertFalse(replay.profile_check(d, data)["passed"])
            data["global_guides"][1] -= .01
            index = np.searchsorted(data["guides"]["v"], .5)
            data["guides"]["x"][0][index] += .01
            self.assertFalse(replay.profile_check(d, data)["passed"])

    def test_closed_interval_is_r2_and_center_inflection_is_distinct(self):
        d = b05_model.Design(12, saturation=(0., .13, .42, .92, 1.))
        closed = replace(d, response=7, saturation=(0., .13, .42, .42, .92, 1.))
        theta = d.reset.copy()
        theta[appearance.FOLLOW], theta[-2] = -.9, .9
        for model in (d, closed):
            data = replay.curves(model, theta)
            check = replay.profile_check(model, data)
            self.assertTrue(check["passed"], check)
            self.assertIsNone(check["inflection_span"])
            self.assertEqual(check["inflection_v"], [.13, .42, .92])
            self.assertEqual(b02_replay._iterative_inverses(model), ())
        np.testing.assert_allclose(replay.curves(d, theta)["guides"]["x"], data["guides"]["x"], atol=1.e-14)
        self.assertEqual(replay.standardized(d), replay.standardized(closed))
        reset = replay.profile_check(closed, replay.curves(closed, closed.reset))
        self.assertTrue(reset["passed"], reset)
        self.assertEqual(reset["max_curvature"], 0.)
        self.assertEqual(reset["inflection_v"], [])

    def test_extrema_on_each_half_agree_with_dense_sampling_and_reflection(self):
        heights = (.02, .13, .43, .54, .77, .98)
        for geometry in b05_model.RAMPS:
            d = b05_model.Design(12, response=7, geometry=geometry, saturation=heights)
            ramp = b04_replay._ramp(d)
            standard = replay.standardized(d)
            theta = d.reset.copy()
            theta[appearance.FOLLOW], theta[-2] = .9, -.9
            actual = replay.peaks(d, replay.curves(d, theta)["guides"])
            self.assertEqual(len(actual["halves"]), 4)
            for j, (a, b, c) in enumerate((heights[:3], heights[-3:])):
                t = np.linspace(0., 1., 100001)
                rate = .9 * .25 / (c - a)
                k = rate * ramp.deriv(2)(t) / (1. + (rate * ramp.deriv()(t))**2)**1.5
                for i, endpoint in enumerate((a, c)):
                    width = abs(endpoint - b)
                    idx = 2 * j + i
                    half = actual["halves"][idx]
                    self.assertEqual(half["curvature_guide"], .5)
                    self.assertEqual(half["second_derivative_guide"], .5)
                    self.assertAlmostEqual(half["max_curvature"], k.max() / width, places=7)
                    self.assertAlmostEqual(half["curvature_v"], endpoint + (b - endpoint) * t[k.argmax()], places=5)
                    self.assertAlmostEqual(half["max_second_derivative"], rate * ramp.deriv(2)(.5) / width)
                    self.assertAlmostEqual(half["second_derivative_v"], .5 * (b + endpoint))
                    for name, value in half.items():
                        self.assertAlmostEqual(value, standard["halves"][idx][name], places=10)

    def test_b04_reference_peaks_and_six_knot_support(self):
        d = b04_model.Design(12, geometry=2, saturation=(.05, .55, .6, .88, .99))
        theta = d.reset.copy()
        theta[appearance.FOLLOW], theta[-2], theta[-1] = -.81, .42, -.15
        data = b04_replay.curves(d, theta)
        original = b04_replay.profile_check(d, data)
        measured = replay.profile_check(d, data)
        self.assertTrue(measured["passed"], measured)
        for key in ("max_curvature", "max_second_derivative"):
            self.assertAlmostEqual(measured[key], original[key], places=10)
        levels = (.02, .22, .36, .74, .91, .95)
        d = b05_model.Design(12, response=7, saturation=levels)
        v = np.array([.1, .5, .8])
        support, _ = b03_replay._intent("highlight_color", None, v=v, knots=levels)
        np.testing.assert_array_equal(support, [False, False, True])
        controls = replay.sensitivity(d, d.reset, reset=True)["controls"]
        self.assertEqual(len(controls), 7)
        self.assertNotIn("midtone_color", controls)
        for key in ("shadow_color", "highlight_color"):
            self.assertAlmostEqual(controls[key]["directness"], 1.)
            self.assertLess(controls[key]["leakage"], 1.e-12)
