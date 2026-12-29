"""Physical replay of signed B04 pixels, saturation contours and retained starts."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b02_replay, b03_model, b04_model, b04_replay as replay, control_appearance as appearance, full,
)


class ReplayTests(TestCase):
    def test_visible_shape_and_signed_guides_on_narrow_spans(self):
        levels = (0., .01, .02, .99, 1.)
        for design in (b03_model.Design(4, 6, saturation=levels),
                       b04_model.Design(9, geometry=8, response=4, skew=1., saturation=levels),
                       b04_model.Design(9, geometry=9, response=6, skew=-.71, saturation=levels)):
            with self.subTest(code=design.key):
                theta = design.reset.copy()
                theta[appearance.CONTRAST], theta[appearance.PIVOT] = 2.31, -.47
                theta[appearance.FOLLOW], theta[-2], theta[-1] = .78, -.43, -.89
                data = replay.curves(design, theta)
                check = replay.profile_check(design, data)
                self.assertTrue(check["passed"], check)
                self.assertLess(check["pixel_error"], 1.e-11)
                self.assertEqual(len(check["inflection_v"]), 3)
                self.assertEqual(check["min_hue_gap"], 60.)
                self.assertGreater(check["max_curvature"], 0.)
                self.assertLessEqual(check["max_curvature"], check["max_second_derivative"])
                if check["smooth"]:
                    self.assertLess(check["max_curvature_jump"], 1.e-6)
                data["guides"]["x"][0][5] += .01
                self.assertFalse(replay.profile_check(design, data)["passed"])

    def test_curvature_extrema_between_samples(self):
        knots = np.array([.02, .10, .48, .83, .98])
        bands = np.array([[.23, .51, .55]])
        for geometry, peak in ((0, 3.), (8, 3.75), (9, 2.5)):
            ramp = replay._ramp(b04_model.Design(9, geometry=geometry))
            result = replay._peaks(ramp, knots, bands)
            t = np.linspace(0., 1., 100001)
            slope = .28 / .46 * ramp.deriv()(t)
            curvature = .28 / (.46 * .08) * ramp.deriv(2)(t) / (1. + slope**2)**1.5
            self.assertAlmostEqual(result["max_curvature"], curvature.max(), places=7)
            self.assertAlmostEqual(result["max_second_derivative"], .28 / (.46 * .08) * peak)
            self.assertEqual(replay._peaks(ramp, knots, bands * 0.)["max_curvature"], 0.)

    def test_only_active_color_controls_enter_projections_and_travel(self):
        removed = b04_model.Design(9, response=1)
        rows = replay.sensitivity(removed, removed.reset)["controls"]
        for name in ("shadow_color", "midtone_color", "highlight_color"):
            row = rows[name]
            self.assertIsNone(row["saturation_overlap"])
            self.assertEqual(row["global_overlap"], row["contrast_overlap"])
            self.assertFalse(row["dead"])
        fixed = b04_model.Design(9, color=7, response=2)
        self.assertEqual(len(replay.controls(fixed)[0]), 7)
        wide = b04_model.Design(9, response=3)
        theta = wide.reset.copy()
        theta[appearance.FOLLOW] = .94
        row = replay.sensitivity(wide, theta)["controls"]["shadow_color"]
        np.testing.assert_allclose(row["travel"], [1.91, .03])
        self.assertFalse(row["at_bound"])

    def test_integrated_tone_and_stricter_hue_guard_on_actual_pixels(self):
        scene = np.array([[-.1, -.08, -.25], [0., 0., 0.], [.18, .18, .18], [8., 4., .75]])
        design = b04_model.Design(13, response=5, skew=-1., hue_gap=.01)
        self.assertEqual(b02_replay._iterative_inverses(design), ("T",))
        theta = design.reset.copy()
        theta[appearance.FOLLOW], theta[-2], theta[-1] = -.9, .3, .9
        screens = b02_replay.screen(design, theta, scene, "xyz", None)
        self.assertTrue(all(s["passed"] for s in screens.values()), screens)
        self.assertEqual(screens["tone"]["inverse"], "numerical")
        self.assertTrue(screens["open_roundtrip"]["analytic_outside_tone"])
        # Shrink the last-to-first sector to a gap that passes the old floor.
        theta[full.WARP][2] = -59.995
        self.assertTrue(design.base.certified(theta[full.WARP]))
        self.assertAlmostEqual(replay.curves(design, theta)["min_hue_gap"], .005)
        check = b02_replay.screen(design, theta, scene, "xyz", None)["hue_density"]
        self.assertFalse(check["certified"])
        self.assertFalse(check["passed"])

    def test_two_start_omissions_apply_training_veto_before_scoring_holdout(self):
        d = SimpleNamespace(origin=np.array([.25]), reset=np.array([.25]), mask=lambda _: None,
                            certified=lambda _: True, warp_values=lambda z: z)
        backend = SimpleNamespace(decode=lambda z, *_: z, render=lambda z, *_, **kw: (None, np.array([z, 1. - z])))
        starts = [dict(start=i, best_unit=[z], loss=z**2, feasibility=dict(passed=i != 0))
                  for i, z in enumerate([.01, .2])]
        fit = dict(starts=starts, start=1, unit=[.2], loss=.2**2, reset_loss=.25**2,
                   reset_feasibility=dict(passed=True))
        result = replay._sensitivity_scores(d, backend, "xyz", fit, None, np.zeros((2, 1)),
                                            np.ones(2, bool), np.ones(2), np.array([True, False]))
        self.assertEqual(result["half"], result["omit"][1])
        self.assertEqual([r["start"] for r in result["omit"]], [1, None])
        self.assertAlmostEqual(result["omit"][0]["holdout"], .8**2)
        self.assertAlmostEqual(result["omit"][1]["holdout"], .75**2)
