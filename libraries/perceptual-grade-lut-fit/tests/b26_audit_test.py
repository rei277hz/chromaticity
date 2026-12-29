"""Audit the chosen Tone tangents, isolated slider responses and both signed charts."""
from dataclasses import replace
import json
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import b26_audit as study, b26_model as model


def design(law):
    return model.design_from(replace(study.b25_model.design(), saturation=(.05, .3, .55, .775, 1.)), law)


class AuditTests(TestCase):
    def test_isolated_adaptive_tangents_and_full_signed_replay(self):
        d = design("adaptive")
        scene = np.array([[0., 0., 0.], [.1, .5, .7], [-.12, .03, .2], [1., 1., 1.], [16., 8., 2.]])
        z = d.origin.copy()
        z[9:12] += [.015, -.04, .05]
        z[model.alt_tone.FIT] = .8
        z[list(d.regional_indices)] = .3, .7
        edited = z.copy()
        edited[0] = 0.
        rows = [dict(mode="xyz", grade=key, unit=u.tolist()) for key, u in (("normal", z), ("limited", edited))]
        result = study.audit(d, rows, scene, weights=([0., 1.], [1., 2., 1.]))
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["failures"], ["limited exposure endpoint"])
        self.assertEqual(result["grade_endpoints"], 1)
        self.assertEqual(result["roundtrip_failures"], 0)
        self.assertLess(result["regional"]["peak_curvature"], 15.)
        self.assertLess(result["reset"]["identity_error"], 1.e-8)
        row = result["grades"][0]
        self.assertEqual(len(row["travel"]), 60)
        self.assertTrue(row["tone"]["monotone"])
        theta = model.decode(z, d.mask("xyz"), d)
        target = study.alt_order_knots.knots(d.locations)[0]
        expected = model.prepare(theta, target, d)[-1]
        previous = model.prepare(theta, target, design("original"))[-1]
        np.testing.assert_allclose(row["tone"]["tangents"], expected, atol=1.e-12)
        self.assertFalse(np.allclose(previous, expected))

    def test_threshold_is_inactive_at_zero_softness_and_measured_per_chart(self):
        d = design("knee")
        z = d.origin.copy()
        points = np.array([[50., 0., 0.], [50., 15., 0.], [50., 50., 0.], [50., 1., 0.]])
        support = study._supports(4, ([0., 3.], [1., 0.]))
        name = "vivid_threshold"
        inactive = study._responses(d, z, points, support)
        self.assertEqual(inactive["holdout"][name]["status"], "inactive")
        self.assertTrue(any(name in reason for reason in study._response_failures("grade", inactive)))
        z[model.TAPER] = .72
        z[model.THRESHOLD] = .01
        response = study._responses(d, z, points, support)
        first = response["holdout"][name]
        self.assertEqual(first["status"], "active")
        self.assertEqual(first["physical_travel"], [.01, .99])
        self.assertFalse(first["travel_passed"])
        self.assertNotEqual(first["effective_travel"], response["validation"][name]["effective_travel"])
        self.assertIn("grade vivid_threshold lacks 5% travel on holdout", list(study._response_failures("grade", response)))

    def test_effective_travel_and_local_response_gate_only_new_controls(self):
        low = dict(status="active", negligible_span=False, travel_passed=False, new=True)
        weak = dict(low, travel_passed=True, negligible_span=True)
        sample = dict(holdout=dict(old=dict(low, new=False), low=low, weak=weak))
        self.assertEqual(list(study._response_failures("grade", sample)),
                         ["grade low lacks 5% travel on holdout", "grade weak has negligible response on holdout"])

    def test_invalid_support_cannot_mask_bad_samples(self):
        for weights in (([1.],), ([0.], [1.]), ([1.], [-1.]), ([1.], [np.nan]), ([1.], [1., 2.])):
            with self.assertRaises(ValueError):
                study._supports(2, weights)
        with self.assertRaises(ValueError):
            study.audit(design("original"), [], np.zeros((3, 3)))
