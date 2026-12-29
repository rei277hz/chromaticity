"""B11 can admit small finite inverse drift while retaining strict diagnostics."""
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b02_replay as replay, b03_feasibility, b09_metrics, b10_model, b11_model,
)


class InverseTests(TestCase):
    def test_chart_and_synthetic_counts_use_the_same_samples(self):
        strict = replay.ROUNDTRIP_TOLERANCE
        limit = b11_model.Design.inverse_tolerance
        self.assertEqual((strict, limit), (2.e-8, 1.e-6))
        errors = np.array([strict, np.nextafter(strict, 1.), limit, np.nextafter(limit, 1.), 0.])
        rows = np.ones((len(errors), 3))
        paired = replay._inverse_summary(rows, 2, errors, tolerance=limit)
        self.assertFalse(paired["passed"])
        self.assertEqual((paired["chart_failures"], paired["probe_failures"]), (0, 1))
        old = replay._inverse_summary(rows, 2, errors, tolerance=strict)
        self.assertNotIn("strict", old)
        self.assertEqual((old["chart_failures"], old["probe_failures"]), (1, 2))
        for field in ("tolerance", "failures", "chart_failures", "probe_failures"):
            self.assertEqual(paired["strict"][field], old[field])

    def test_nonfinite_inverse_and_unrelated_drift_still_fail(self):
        errors = np.array([0., np.nan, np.inf, 5.e-7])
        s = replay._inverse_summary(np.ones((4, 3)), 2, errors, tolerance=1.e-6,
                                    extra=np.array([True, False, False, False]))
        self.assertFalse(s["passed"])
        self.assertIsNone(s["max_error"])
        self.assertEqual((s["failures"], s["nonfinite"], s["strict"]["failures"]), (3, 2, 4))

    def test_tone_landmarks_slopes_and_joins_keep_original_limits(self):
        for endpoint, jump, slope, inverse in (
            (1.1e-8, 0., 1., 0.), (0., 1.1e-7, 1., 0.), (0., 0., 0., 0.),
            (0., 0., 1., np.nan), (0., 0., 1., 1.1e-6),
        ):
            s = dict(tolerance=1.e-6, passed=True, strict=dict(tolerance=2.e-8))
            replay._verify_tone(s, (endpoint, jump, slope, np.array([0., inverse])), False)
            self.assertFalse(s["passed"])

    def test_training_and_full_screen_share_bound_and_preserve_strict_failure(self):
        design = b11_model.Design()
        self.assertFalse(hasattr(b10_model.Design(), "inverse_tolerance"))
        scene = np.array([[-.1, -.08, -.25], [0., 0., 0.], [.18, .18, .18], [8., 4., .75]])
        endpoints, jump, slope, errors = replay._probes(design, design.reset)
        self.assertGreater(len(errors), 1000)
        self.assertLess(float(errors.max()), 2.e-8)
        injected = (endpoints, jump, slope, np.array([2.e-8, 4.e-7, 1.e-6]))
        with patch.object(replay, "_probes", return_value=injected):
            screens = replay.screen(design, design.reset, scene, "xyz", None)
            training = b03_feasibility.feasibility(design, design.reset, scene, "xyz")
        json.dumps(training, allow_nan=False)
        self.assertTrue(training["passed"], training)
        self.assertFalse(training["strict_passed"])
        self.assertEqual(training["strict_failures"], {"tone": screens["tone"]})
        tone = screens["tone"]
        self.assertEqual((tone["inverse_probe_count"], tone["inverse_probe_failures"]), (3, 0))
        self.assertEqual(tone["strict"]["inverse_probe_failures"], 2)
        self.assertTrue(all(s["passed"] for s in screens.values()))
        self.assertTrue(all(s["strict"]["passed"] == (k != "tone") for k, s in screens.items()))

        fit = dict(passed=True, strict_passed=False, screens=screens, profile=dict(passed=True, smooth=True),
                   diagnostics=dict(passed=True), holdout=dict(photo=dict(loss=1.)),
                   audit=dict(base=dict(holdout=1.), controls={}), starts=[], penalty_cost=0., objective=1., loss=1.)
        cell = dict(status="interior", old_limit=False, travel=[.5, .5], stage_travel=[.5, .5], chart_travel=[.5, .5])
        fit["audit"]["controls"] = {design.names()[i]: cell for i in np.flatnonzero(design.mask("xyz"))}
        b09_metrics.check_fit(design, "xyz", fit, "photo", 0.)
        with self.assertRaises(ValueError):
            b09_metrics.check_fit(design, "xyz", dict(fit, strict_passed=True), "photo", 0.)
        tone["max_inverse_error"] = 1.1e-6
        with self.assertRaises(ValueError):
            b09_metrics.check_fit(design, "xyz", fit, "photo", 0.)
