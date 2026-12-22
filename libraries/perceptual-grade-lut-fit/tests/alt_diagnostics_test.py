"""Stage diagnostics must check the actual composed model, including the baseline."""
import json
import unittest
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_black, alt_diagnostics as diagnostics, alt_model as model, alt_output, alt_output_controls, alt_toning,
    control_appearance as response, control_model, full,
)


_SCENE = np.asarray([[0., 0., 0.], [.02, .1, .05], [.18, .18, .18], [-.1, .6, -.1],
                     [-.02, -.01, -.05], [.04, 0., .2], [1., .01, .3], [8., 8., 8.]])
_WEIGHTS = np.asarray([0., .5, 1., 0., .25, 1., .25, .5])
_HOLDOUT = np.arange(len(_SCENE)) % 2 == 0


def measure(theta, design, mode):
    return diagnostics.measure(theta, design, _SCENE, mode, np.zeros_like(_SCENE), _WEIGHTS,
                               {"holdout": _HOLDOUT, "fit": ~_HOLDOUT})


class DiagnosticsTest(unittest.TestCase):
    def test_baseline(self):
        for mode in ("xyz", "aces"):
            result = measure(model.BASELINE.reset, model.BASELINE, mode)
            names = ["warp", "tone", "follow", "black", "toning", "appearance"]
            if mode == "aces":
                names.append("output")
            self.assertEqual(list(result["screens"]), names)
            self.assertEqual(list(result["curves"]), names)
            for stage in names:
                self.assertTrue(result["screens"][stage]["passed"], (stage, result["screens"][stage]))
                self.assertTrue(result["curves"][stage])
            self.assertEqual(result["screens"]["follow"]["chart"], len(_SCENE))
            json.dumps(result, allow_nan=False)

    def test_stage_inputs(self):
        design = model.Design.make({
            "warp": ("density-protect", "exposure-1"),
            "tone": ("tone-kernel-direct",),
            "black": ("black-endpoint-tone",),
            "toning": ("tint-root",),
            "appearance": ("sat-smooth",),
            "output": ("power-half",),
        })
        theta = design.reset.copy()
        theta[full.WARP.start:full.WARP.start + 2] = .31, 32.
        theta[9:11] = .25, 4.
        theta[response.FOLLOW], theta[alt_black.LEVEL] = .8, 3.
        theta[alt_toning.PAIRS] = 1.5
        theta[response.CONTRAST], theta[response.STRENGTH] = 1.6, 1.7
        theta[alt_output._L] = 1.4
        checks = diagnostics._CHECKS["output"]
        with patch.object(checks, "screen", wraps=checks.screen) as inspect:
            result = measure(theta, design, "aces")
        options, _, incoming = inspect.call_args.args
        self.assertEqual(options, ("power-half",))
        settings = jnp.asarray(theta)
        rgb = model.apply("output", design, settings, incoming)
        pixels, coords = control_model.score_rgb(rgb, "aces")
        expected = model.render(settings, _SCENE, mode="aces", design=design)
        np.testing.assert_allclose(pixels, expected[0], atol=1.e-10)
        np.testing.assert_allclose(coords, expected[1], atol=1.e-9)
        for stage, record in result["screens"].items():
            self.assertTrue(record["passed"], (stage, record))
        self.assertEqual(result["screens"]["tone"]["inverse"], "analytic")
        self.assertEqual(result["screens"]["output"]["roll_off"], .5)
        self.assertLess(result["screens"]["follow"]["max_brightness_error"], 1.e-10)
        json.dumps(result, allow_nan=False)

    def test_invalid_stages(self):
        record, series = diagnostics._safe({"passed": True}, {"gain": [[0.], [float("inf")]]})
        self.assertFalse(record["passed"])
        self.assertIsNone(series["gain"][1][0])
        _, record, _ = diagnostics._check_follow(model.BASELINE.reset, _SCENE, np.zeros(len(_SCENE)))
        self.assertFalse(record["passed"])
        self.assertEqual(record["failures"], len(_SCENE))
        with self.assertRaises(ValueError):
            measure(model.BASELINE.reset, model.BASELINE, "unknown")

    def test_interleaved_inputs_and_fixed_output(self):
        d = model.Design.make({"tone": ["tone-source-gap"], "warp": ["drop-midpoint-density"],
                               "output": ["rgc-fixed-half"]}, order="HTSBNDCE")
        theta = d.reset.copy()
        theta[9:11] = -.75, 4.
        theta[full.WARP.start:full.WARP.start + 3] = .3, 32., 10.
        theta[response.FOLLOW], theta[alt_black.LEVEL] = .4, 2.
        theta[alt_toning.PAIRS] = .8
        theta[response.CONTRAST], theta[response.STRENGTH] = 2., 1.5
        with patch.object(alt_output_controls, "screen", wraps=alt_output_controls.screen) as capture:
            result = measure(theta, d, "aces")
        self.assertEqual(list(result["screens"]), ["hue", "tone", "follow", "saturation", "black", "toning",
                                                   "density", "compression", "exposure", "output"])
        for name, screen in result["screens"].items():
            self.assertTrue(screen["passed"], (name, screen))
        self.assertEqual(result["screens"]["tone"]["source_shift_ev"], -.75)
        options, settings, rows = capture.call_args.args
        self.assertEqual(options, ("rgc-fixed-half",))
        expected = model.render(theta, _SCENE, mode="aces", design=d)
        actual = control_model.score_rgb(alt_output_controls.apply(options, settings, rows), "aces")
        for got, wanted in zip(actual, expected, strict=True):
            np.testing.assert_allclose(got, wanted, atol=1.e-8)
        json.dumps(result, allow_nan=False)
