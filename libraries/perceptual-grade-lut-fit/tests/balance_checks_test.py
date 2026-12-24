"""Signed probes, closed-form recovery and actual linear Hue diagnostics."""
import json
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_black, alt_tone, balance_checks as checks, balance_model as model,
    control_appearance as appearance, control_toning_search as search, full, warp_checks,
)


_SCENE = np.array([[0., 0., 0.], [.03, -.2, .5], [.3, .3, .3], [-.4, -.3, -.5], [4., 3., 1.]])


def _settings(design):
    settings = design.reset.copy()
    settings[alt_black.LEVEL] = 7.
    settings[9:12] = [1.9, 1.91, 720.]
    settings[alt_tone.SHADOW] = -.5
    settings[alt_tone.FIT] = 1.3
    settings[appearance.FOLLOW] = .3
    settings[list(appearance.APPEARANCE_INDICES)] = [1.2, -.25, .17, .37, .25]
    anchors = settings[full.WARP][:-1].reshape(6, 5)
    anchors[:, 0] = [-.5, .1, -.35, .46, .25, -.22]
    anchors[:, 1] = [-45., 12., 70., 23., -13., 150.]
    anchors[:, 2] = [15., 12., 21., -2., -12., 14.]
    anchors[:, 3] = [.3, -.2, -.3, .6, .1, .9]
    anchors[:, 4] = [25., -52., 5., 0., 32., 7.]
    return np.where(design.mask("aces"), settings, design.reset)


class BalanceChecksTest(unittest.TestCase):
    def test_linear_and_rational(self):
        for d in (model.BASELINE, model.Design("TDBNH", "CS", "linear", (
                "black-quadratic", "drop-follow", "drop-tangent", "sat-gain", "comp-knee-default",
                "comp-slope-zero", "threshold-only", "tint-opponent", "drop-middle", "tint-white")),
                  model.Design("TBXN", "SC", "linear", (
                      "drop-midpoint-hue", "drop-midpoint-density", "drop-exposure", "drop-black",
                      "sat-contrast", "comp-rational", "tint-extend", "cmy-amount"))):
            with self.subTest(model=d.key):
                theta = _settings(d)
                with patch.object(warp_checks, "_display", wraps=warp_checks._display) as display:
                    screens = checks.screen(d, theta, _SCENE, "aces", [1., 0., 0., 0., 0.])
                    self.assertEqual(display.call_args.kwargs["options"], d.output)
                self.assertTrue(all(s["passed"] for s in screens.values()), screens)
                self.assertTrue(screens["open_roundtrip"]["analytic_inverse"])
                self.assertLess(screens["tone"]["max_landmark_error"], 1.e-8)
                hue = screens["hue_density" if "X" in d.order else "hue"]
                self.assertEqual(len(hue["slope_jumps"]), 6 if "drop-midpoint-hue" in d.edits else 12)
                self.assertEqual(hue["knot_degrees"][0], 30)
                self.assertEqual(hue["max_slope_jump"] > 0., d.hue == "linear")
                for stage in screens.values():
                    self.assertEqual(stage["chart"], len(_SCENE))
                series = checks.curves(d, theta)
                json.dumps([screens, series], allow_nan=False)
                for h, values in series.values():
                    np.testing.assert_array_equal(h, np.arange(361))
                    self.assertAlmostEqual(values[0], values[-1])
                if "drop-exposure" in d.edits:
                    np.testing.assert_allclose(series["Exposure (EV)"][1], 0.)
                if d.hue == "linear":
                    angles = np.array(hue["knot_degrees"])
                    slopes = np.asarray(series["Hue rate"][1])[:-1]
                    np.testing.assert_allclose(slopes[(angles + 1) % 360] - slopes[angles - 1],
                                               hue["slope_jumps"], atol=1.e-9)

    def test_analytic_inverse_required(self):
        @jax.jit
        def loop(x):
            return jax.lax.fori_loop(0, 10, lambda i, y: .5 * y, x)
        self.assertTrue(checks._has_iteration(jax.make_jaxpr(loop)(1.).jaxpr))
        for edits in model.REDUCTIONS:
            d = model.Design(edits=edits)
            with self.subTest(edits=edits):
                self.assertTrue(checks._analytic(d))

    def test_reduced_control_settings(self):
        d = model.Design(edits=("comp-knee-default", "drop-shadow", "drop-follow", "sat-gain"))
        active = d.mask("xyz")
        unit = search.tasks([d], "xyz", starts=8)[3][2]
        theta = model.decode(unit, active, d)
        self.assertAlmostEqual(float(theta[appearance.KNEE]), .65)
        self.assertAlmostEqual(float(theta[appearance.CONTRAST]), 1.)
        self.assertAlmostEqual(float(theta[appearance.FOLLOW]), 0.)
        self.assertAlmostEqual(float(theta[alt_tone.SHADOW]), 0.)
        np.testing.assert_allclose(checks._tone_error(d, theta), 0., atol=1.e-8)
        probes = checks._stress("B", d, theta)
        self.assertIn(-d.locations[6] * d.locations[9], probes[:, 0])
