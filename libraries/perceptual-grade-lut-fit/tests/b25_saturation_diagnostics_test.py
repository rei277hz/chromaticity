"""Coverage, chart response and travel are measured on the frozen split."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import b25_model
from color_tools.perceptual_grade_lut_fit import b25_saturation_diagnostics as diagnostics
from color_tools.perceptual_grade_lut_fit import b25_saturation_model as model


def points(q):
    q = np.asarray(q)
    return np.stack((np.sqrt((1. - q) * (1. + q)) / diagnostics._SCALE, q, np.zeros_like(q)), axis=-1)


class SaturationDiagnosticsTests(unittest.TestCase):
    def test_signed_rays_and_black(self):
        values = points(np.array([0., .2, .7, 1.]))
        values[:, 0] *= -1.
        np.testing.assert_allclose(diagnostics.saturation(values), [0., .2, .7, 1.], atol=1.e-14)
        np.testing.assert_array_equal(diagnostics.saturation(np.zeros((1, 3))), [0.])

    def test_weighted_coverage_includes_closed_upper_endpoint(self):
        q = np.array([0., .05, .15, .30, .50, .70, 1.])
        mass = np.arange(1., 8.)
        mass /= mass.sum()
        result = diagnostics.coverage(q, mass, .30)
        np.testing.assert_allclose(result["photo_mass"], np.r_[mass[:5], mass[5:].sum()], atol=1.e-14)
        self.assertAlmostEqual(result["below_pivot"], mass[:3].sum())
        self.assertAlmostEqual(result["effective_samples"], 1. / (mass @ mass))

    def test_measured_travel_can_fail_despite_physical_room(self):
        fitted = points([.4, .6])
        probes = points([[.4, .6], [.402, .61], [.399, .599], [.6, .8]])
        mass = np.array([.75, .25])
        result, local = diagnostics.response(fitted, probes, (.5, .495, .505), mass)
        np.testing.assert_allclose(local, [.002, .01], atol=1.e-14)
        np.testing.assert_allclose(result["physical_travel"], [.5, .5])
        np.testing.assert_allclose(result["effective_travel"], np.array([.001, .2]) / .201)
        self.assertEqual(result["status"], "active")
        self.assertFalse(result["travel_passed"])

    def test_inactive_saturation_reports_chart_change_at_the_rim(self):
        # All samples have q=1, but the raw opponent vector still moves.
        fitted = np.array([[0., 1., 0.], [0., 1., 0.]])
        probes = np.broadcast_to(fitted, (4, 2, 3)).copy()
        probes[:, :, 1] = np.array([.99, 1.01, .2, 3.])[:, None]
        result, _ = diagnostics.response(fitted, probes, (.5, .495, .505), np.array([.75, .25]))
        self.assertEqual(result["status"], "inactive")
        self.assertEqual(result["effective_travel"], [0., 0.])
        self.assertGreater(result["chart_rms_per_percent"], 0.)
        self.assertFalse(result["travel_passed"])

    def test_split_uses_positive_photo_weights_and_stage_input(self):
        scene = np.array([[.3, .2, .1], [.1, .9, .2], [.55, .6, .1], [.12, .2, .3]])
        chart = SimpleNamespace(pixels=scene, holdout=np.array([False, True, True, True]), size=256)
        mass = np.array([8., 3., 1., 0.])
        d = b25_model.design()
        theta = model.decode(d.origin, d.mask("xyz"), d)
        with patch.object(diagnostics, "_TRACE", return_value=points([.10, .60])) as trace:
            row = diagnostics.measure(d, theta, d.origin, "xyz", chart, mass)
        np.testing.assert_array_equal(trace.call_args.args[1],
                                      scene[[1, 2]] @ diagnostics.linear.XYZ_D65_TO_AP1.T)
        self.assertEqual(row["split"], "holdout")
        self.assertEqual(row["supported_pixels"], 2)
        np.testing.assert_allclose(row["photo_mass"], [0., .75, 0., 0., .25, 0.], atol=1.e-14)
        self.assertEqual(set(row["response"]), {"saturation_contrast", "saturation_stops"})
        self.assertNotIn("anchors", row)
        self.assertNotIn("slider_response", row["curve"])
        chart.size = 512
        with patch.object(diagnostics, "_TRACE", return_value=points([.7, .1, .6])):
            row = diagnostics.measure(d, theta, d.origin, "xyz", chart, mass)
        self.assertEqual(row["split"], "validation")
        self.assertEqual(row["supported_pixels"], 3)
        self.assertAlmostEqual(row["photo_mass"][-1], 8. / 12.)

    def test_rational_variants_share_ratio_curve_but_use_different_lightness(self):
        values = {}
        for variant in ("rational-ja", "rational-hk"):
            d = model.design(variant)
            unit = d.origin.copy()
            unit[model.GAIN] = .65
            unit[model.CONTRAST] = .75
            theta = model.decode(unit, d.mask("xyz"), d)
            pivot = model.pivot_value(theta, d)
            values[variant] = diagnostics.curve(d, theta, float(pivot))
        ja, hk = values.values()
        for item in (ja, hk):
            self.assertGreater(item["min_slope"], 0.)
            self.assertLess(item["endpoint_error"], 1.e-15)
            self.assertIsNone(item["ja_gain"][-1])
        np.testing.assert_allclose(ja["output"], hk["output"], atol=2.e-15)
        np.testing.assert_allclose(ja["ja_gain"][:-1], 1.)
        self.assertGreater(np.max(np.abs(np.asarray(hk["ja_gain"][:-1]) - 1.)), .01)

    def test_reset_pivot_is_inactive_and_neutral_winner_has_no_gate_exception(self):
        d = model.design("rational-ja")
        theta = model.decode(d.origin, d.mask("aces"), d)
        chart = SimpleNamespace(pixels=np.array([[.4, .2, .1], [.2, .4, .8]]), size=512)
        with patch.object(diagnostics, "_TRACE", return_value=points([.3, .6])):
            result = diagnostics.measure(d, theta, d.origin, "aces", chart, np.ones(2))
        pivot = result["response"]["saturation_pivot"]
        self.assertEqual(pivot["status"], "inactive")
        self.assertTrue(pivot["negligible_span"])
        self.assertFalse(pivot["travel_passed"])

    def test_lgg_reports_coverage_and_overlapping_slider_curves(self):
        d = model.design(model.LGG)
        theta = model.decode(d.origin, d.mask("xyz"), d)
        incoming = points([.06, .12, .21, .6])
        mass = np.array([2., 1., 4., 3.])
        chart = SimpleNamespace(pixels=incoming, size=512)
        with patch.object(diagnostics, "_TRACE", return_value=incoming):
            row = diagnostics.measure(d, theta, d.origin, "xyz", chart, mass)
        self.assertIsNone(row["pivot"])
        self.assertIsNone(row["below_pivot"])
        self.assertEqual(row["anchors"], [.15, .45])
        np.testing.assert_allclose(row["photo_mass_below_anchors"], [.3, .7])
        lift, gamma, gain = ("saturation_lift_stops", "saturation_gamma_stops", "saturation_gain_stops")
        self.assertEqual(set(row["response"]), {lift, gamma, gain})
        for response in row["response"].values():
            self.assertEqual(response["status"], "active")
            self.assertTrue(response["travel_passed"])
        cosines = {(item["first"], item["second"]): item["cosine"] for item in row["response_cosines"]}
        self.assertEqual(set(cosines), {(lift, gamma), (lift, gain), (gamma, gain)})
        self.assertTrue(all(0. < c < 1. for c in cosines.values()))
        curve = row["curve"]
        q = np.asarray(curve["input"])
        np.testing.assert_allclose(curve["output"], q, rtol=1.e-14, atol=1.e-14)
        self.assertTrue(set(row["anchors"]) <= set(q))
        sampled = {name: np.asarray(values) for name, values in curve["slider_response"].items()}
        self.assertEqual(set(sampled), {lift, gamma, gain})
        for values in sampled.values():
            self.assertEqual(values.shape, q.shape)
            np.testing.assert_allclose(values[[0, -1]], 0., atol=1.e-14)
        np.testing.assert_allclose(sampled[gain][q < .15], 0., atol=1.e-14)
        for values in sampled.values():
            self.assertTrue(np.all(values[(q > .45) & (q < .75)] > 0.))
