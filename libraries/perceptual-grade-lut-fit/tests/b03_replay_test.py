"""B03 signed replay, visible saturation shape and training-only start reselection."""
import json
from types import SimpleNamespace
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b02_color, b02_replay, b03_feasibility, b03_model, b03_replay as replay, control_appearance as appearance,
)


class ReplayTests(unittest.TestCase):
    def test_flat_tails_independent_bends_and_actual_pixel_guides(self):
        for color in (5, 6, 7, 8):
            levels = (.08, .22, .36, .71, .91) if color % 2 else (0., .01, .02, .99, 1.)
            design = b03_model.Design(10, color, saturation=levels)
            theta = design.reset.copy()
            theta[appearance.CONTRAST] = 2.31
            theta[appearance.PIVOT] = -.47
            theta[appearance.FOLLOW] = .78
            theta[-2:] = [-.43, -.89]
            data = replay.curves(design, theta)
            guides = data["guides"]
            self.assertTrue(set(levels) <= set(guides["v"]))
            check = replay.profile_check(design, data)
            self.assertTrue(check["passed"], check)
            self.assertEqual(check["smooth"], color >= 7)
            self.assertEqual(len(check["inflection_v"]), 3)
            self.assertLess(check["pixel_error"], 1.e-11)
            if color >= 7:
                self.assertLess(check["max_curvature_jump"], 1.e-6)
            else:
                self.assertGreater(check["max_curvature_jump"], 1.)
            guides["x"][0][5] += .01
            self.assertFalse(replay.profile_check(design, data)["passed"])

    def test_inflections_on_tone_boundaries_do_not_count(self):
        knots = np.array([0., .1, .2, .3, 1.])
        edges = np.array([0., .1, .31, .6, 1.])
        result = replay._inflections(knots, edges, np.array([[.2, .4, .6]]))
        self.assertEqual(result["tone_inflections"], [0, 2, 0, 0])
        result = replay._inflections(knots, edges, np.array([[.2, .4, .3]]))
        self.assertEqual(result["inflection_v"], [.1, .3])
        self.assertEqual(result["tone_inflections"], [0, 1, 0, 0])
        self.assertFalse(replay._inflections(knots, edges, np.ones((3, 3)))["inflection_v"])

    def test_asymmetric_support_and_global_overlap(self):
        design = b03_model.Design(4, 8, saturation=(.03, .06, .14, .27, .75))
        theta = design.reset.copy()
        theta[appearance.FOLLOW], theta[-2], theta[-1] = -.61, .12, -.7
        metrics = replay.sensitivity(design, theta)
        self.assertTrue(metrics["passed"])
        controls = metrics["controls"]
        self.assertEqual(len(controls), 9)
        self.assertAlmostEqual(controls["shadow_contrast"]["guide_shift_pp"], 0.)
        for band in ("shadow_color", "midtone_color", "highlight_color"):
            r = controls[band]
            self.assertFalse(r["dead"])
            self.assertAlmostEqual(r["directness"], 1.)
            self.assertLess(r["leakage"], 1.e-12)
            self.assertGreaterEqual(r["global_overlap"] + 1.e-12, max(r["contrast_overlap"], r["saturation_overlap"]))
        self.assertGreater(controls["highlight_color"]["rms"], controls["shadow_color"]["rms"])

    def test_signed_replay_for_weighted_knots(self):
        scene = np.array([[-.1, -.08, -.25], [0., 0., 0.], [.18, .18, .18], [8., 4., .75]])
        design = b03_model.Design(9, 7)
        self.assertEqual(b02_replay._iterative_inverses(design), ())
        theta = design.reset.copy()
        theta[appearance.FOLLOW], theta[-2] = -.9, .9
        check = b03_feasibility.feasibility(design, theta, scene, "xyz")
        self.assertTrue(check["passed"], check)
        json.dumps(check, allow_nan=False)

    def test_axis_inverse_across_plot_heights(self):
        v = np.linspace(0., 1., 257)
        for peak in (100.1, 101., 124., 125., 200., 400.):
            height = b02_color.height(v, peak)
            self.assertTrue(np.all(np.diff(height) > 0.))
            np.testing.assert_allclose(b02_color.position(height, peak), v, rtol=0., atol=1.e-12)

    def test_omissions_and_half_retain_numerical_veto_and_exact_reset(self):
        # Lower training loss always means higher holdout loss. The best
        # training start failed a signed probe. The other two wide and
        # local draws tie each other, with the lower ID selected.
        d = SimpleNamespace(origin=np.array([.25]), reset=np.array([.25]), mask=lambda _: None,
                            certified=lambda _: True, warp_values=lambda z: z)
        backend = SimpleNamespace(decode=lambda z, *_: z, render=lambda z, *_, **kw: (None, np.array([z, 1. - z])))
        starts = [dict(start=i, best_unit=[z], loss=z**2, feasibility=dict(passed=i != 0))
                  for i, z in enumerate([.01, .2, .25, .2])]
        fit = dict(starts=starts, start=1, unit=[.2], loss=.2**2, reset_loss=.25**2,
                   reset_feasibility=dict(passed=True))
        args = (d, backend, "xyz", fit, None, np.zeros((2, 1)), np.ones(2, bool),
                np.ones(2), np.array([True, False]))
        result = replay._sensitivity_scores(*args)
        self.assertIsNone(result["half"]["start"])
        self.assertEqual([r["start"] for r in result["omit"]], [1, 3, 1, 1])
        self.assertAlmostEqual(result["omit"][1]["holdout"], .8**2)
        fit.update(start=0, unit=[.01], loss=.01**2)
        self.assertRaises(ValueError, replay._sensitivity_scores, *args)
        fit["reset_feasibility"]["passed"] = False
        self.assertRaises(ValueError, b03_feasibility.choose, fit, [0])
