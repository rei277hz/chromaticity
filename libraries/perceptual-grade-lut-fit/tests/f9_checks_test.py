"""Numerical checks must follow the fitted family and effective range."""
import json
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_black, alt_tone, alt_toning, control_appearance as appearance,
    f9_checks as checks, f9_model as model, full,
)


_SCENE = np.array([[0., 0., 0.], [.03, -.2, .5], [.3, .3, .3], [-.4, -.3, -.5], [4., 3., 1.]])


class F9ChecksTest(unittest.TestCase):
    def test_wide_and_signed(self):
        for family, shapes in zip(model.BLACKS, (model.SHAPES, (1., 1., .5), (1.5, 3., 2.), (2., 4., .25)),
                                  strict=True):
            design = model.Design(black=family, shapes=shapes, floor=.05, ranges=model.RANGES)
            theta = design.reset.copy()
            theta[9:12] = [1.9, 1.91, 15000.]
            theta[alt_black.LEVEL] = model._NOMINAL_LIFT
            theta[alt_tone.FIT], theta[alt_tone.SHADOW] = 1.85, .2
            theta[appearance.FOLLOW] = -.5
            theta[alt_toning.PAIRS] = [[-3., 2.], [4., -6.], [4., 3.], [2., 8.], [-5., 14.]]
            theta[list(appearance.APPEARANCE_INDICES)] = [1.2, -.25, .17, .37, .25]
            anchors = theta[full.WARP][:-1].reshape(6, 5)
            anchors[:, 0] = [-.85, .3, .7, -.6, .3, .2]
            anchors[:, 1] = [-45., 180., 70., 23., -13., 150.]
            anchors[:, 2] = [15., 12., 21., -2., -12., 14.]
            anchors[:, 3] = [.3, -.2, -.3, .6, .1, 1.1]
            mode = "aces" if family in ("spline", "current") else "xyz"
            screens = checks.screen(design, theta, _SCENE, mode, [1., 0., 0., 0., 0.])
            with self.subTest(family=family):
                self.assertTrue(all(r["passed"] for r in screens.values()), screens)
                self.assertTrue(all(r["chart"] == len(_SCENE) for r in screens.values()))
                self.assertEqual("output" in screens, mode == "aces")
                self.assertTrue(screens["open_roundtrip"]["analytic_inverse"])
                self.assertLess(screens["tone"]["max_landmark_error"], 1.e-8)
                self.assertAlmostEqual(screens["black"]["inverse_amplification"], 20.)
                self.assertAlmostEqual(screens["black"]["min_slope"], .05)
                self.assertAlmostEqual(screens["black"]["max_level"], model.maximum(design))
                self.assertAlmostEqual(screens["exposure"]["min_ev"], -1.7)
                json.dumps([screens, checks.curves(design, theta)], allow_nan=False)

    def test_reject_unsafe_domain(self):
        d = model.BASELINE
        theta = d.reset.copy()
        theta[full.WARP.start] = .51
        record = {"hue_density": {"passed": True}, "exposure": {"passed": True}}
        checks._verify_warp(d, theta, record)
        self.assertFalse(record["exposure"]["passed"])
        self.assertFalse(record["hue_density"]["passed"])
        theta[alt_black.LEVEL] = model.maximum(d) * 1.01
        record = {"passed": True}
        checks._verify_black(d, theta, record)
        self.assertFalse(record["passed"])
        self.assertRaises(ValueError, checks.screen, d, theta, _SCENE, "xyz", np.ones(len(_SCENE) - 1))
