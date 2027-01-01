"""Check physical perturbations, sign partitions and compensation without fitting."""
import json
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import b02_tone, jmh_probes as probes, jmh_shadow as sh


_PIXELS = np.array([[.2, .5, .2], [.01, .01, .01], [.001, .008, .003], [-.02, .02, .1],
                    [-.01, -.01, -.01], [0., 0., 0.], [.000001, .000001, .000001], [1., 1., 1.]])
_WEIGHTS = np.array([4., 3., 1., .5, .25, .25, 1., 0.])


class ProbeTests(unittest.TestCase):
    def test_derivative_projection_and_reach(self):
        x, y = np.eye(3)[:2]
        # Two collinear edits and one orthogonal edit. Half of the ordinary
        # shadows see at least a tenth of the weighted 99th percentile.
        slopes = np.array([x, -2. * x, y, 0. * x])[:, None, :] * np.array([1., .01, 1.])[None, :, None]
        result = probes._summarize(["x", "inverse", "y", "none"], slopes, np.array([.3, .3, .4]),
                                   np.array([True, True, False]))
        self.assertAlmostEqual(result["x"]["reach"], .5)
        self.assertAlmostEqual(result["x"]["cosine"], -1.)
        self.assertAlmostEqual(result["x"]["unique"], 0.)
        self.assertAlmostEqual(result["y"]["unique"], 1.)
        self.assertEqual(result["none"]["unique"], 0.)
        self.assertEqual(result["none"]["reach"], 0.)
        self.assertIsNone(result["none"]["cosine"])
        noise = probes._summarize(["x"], slopes[:1] * 1.e-13, np.array([.3, .3, .4]),
                                  np.array([True, True, False]))
        self.assertEqual(noise["x"]["reach"], 0.)

    def test_tint_support_uses_signed_pre_toning_lightness(self):
        for key in ("current", "s8+l3p5", "m8", "disabled"):
            d = sh.design(key)
            knots = jnp.array([0., *d.layout[3:6], 100., d.layout[6]])
            levels = np.array(knots)
            samples = np.r_[levels, (levels[1:] + levels[:-1]) / 2.]
            j = np.r_[-samples, samples]
            points = jnp.stack([j, np.zeros_like(j), np.zeros_like(j)], axis=1)
            names = [k for k in probes._TINT if k in d.limits]
            for name, supported in zip(names, probes._tint_support(d, names, j), strict=True):
                theta = sh.parameters(d, {name: 1.})
                moved = d.tint_curve(jnp.asarray(theta), points, knots, False)
                np.testing.assert_array_equal(supported, np.any(np.asarray(moved[:, 1:]) != 0., axis=1))

    def test_black_lift_excludes_shadow_pair(self):
        d = sh.design("current")
        # The input is entirely shadow detail but Black raises every sample
        # above Low Midtones, so no Shadows tint edit can affect this grade.
        controls = dict(merged_black_level=24., toning_shadows_a=1.7,
                        toning_shadows_b=-2.9, toning_low_midtones_a=-5.3)
        scene = np.array([.002, .01, .04, .08])[:, None] * np.ones((1, 3))
        result = probes._derivatives(d, controls, scene, np.full(len(scene), .25))
        for stage in ("toning", "grade"):
            for key in sh.SHADOWS:
                row = result[stage][key]
                self.assertEqual((row["rms"], row["unique"], row["reach"]), (0., 0., 0.))
                self.assertIsNone(row["neighbor"])
            self.assertGreater(result[stage][sh.LOW_TINT[0]]["rms"], 0.)

    def test_coverage_keeps_distinct_signs_and_denominators(self):
        scene = np.array([[1., 0., 0.], [.2, -.1, .2], [.2, .1, .2], [.2, .1, .2]])
        lights = np.array([[-1., .5], [2., 1.], [3., -2.], [4., 3.]])
        result = probes._coverage(scene, np.array([.1, .2, .3, .4]), lights, [0., 2., 3.], [0., 1., 3.])
        self.assertAlmostEqual(result["tone_low"], .3)
        self.assertAlmostEqual(result["toning_low"], .3)
        self.assertAlmostEqual(result["negative_ap1"], .2)
        self.assertAlmostEqual(result["negative_linear_j"], .1)
        self.assertAlmostEqual(result["negative_toning_j"], .3)
        for rows in result["intervals"].values():
            self.assertAlmostEqual(sum(r["weight"] for r in rows), 1.)
            self.assertIsNone(rows[-1]["high"])
            for key in ("negative_ap1", "negative_linear_j", "negative_toning_j"):
                self.assertAlmostEqual(sum(r[key] for r in rows), result[key])
        with self.assertRaisesRegex(ValueError, "weights"):
            probes._supported((scene, np.zeros(len(scene))))

    def test_analytic_slope_and_curvature_match_grade_interpolant(self):
        d = sh.design("current")
        theta = sh.parameters(d, sh.mixed(d))
        curve = sh.curve(d, jnp.asarray(theta))
        stats, (x, y, slope, bend) = probes._geometry(curve)
        self.assertGreater(stats["peak_curvature"], 0.)
        self.assertGreater(stats["minimum_slope"], 0.)
        # At C¹ joins the right and left second derivatives may differ.
        mask = np.min(np.abs(x[:, None] - np.array(curve[0])), axis=1) > 1.e-7
        points = jnp.asarray(x[mask])
        value = lambda t: b02_tone.remap(t, curve, 12)
        dy = jax.vmap(jax.grad(value))(points)
        ddy = jax.vmap(jax.grad(jax.grad(value)))(points)
        np.testing.assert_allclose(value(points), y[mask], atol=1.e-10)
        np.testing.assert_allclose(dy, slope[mask], atol=1.e-10)
        np.testing.assert_allclose(100. * np.abs(ddy) / (1. + dy**2)**1.5, bend[mask], atol=1.e-8)

    def test_current_reference_metrics_and_compensation(self):
        d = sh.design("current")
        controls = sh.mixed(d)
        rows = [dict(grade="one", controls=controls, mode="aces")]
        data = probes.measure(d, rows, {"one": (_PIXELS, _WEIGHTS)})
        json.dumps(data, allow_nan=False)
        for key in ("tone_unique", "tint_unique", "tone_reach", "tint_reach"):
            self.assertTrue(0. <= data[key] <= 1.)
        self.assertEqual(set(data["looks"]), {"one", "mixed", "reset"})
        self.assertEqual(data["coverage"]["one"]["samples"], 7)
        self.assertAlmostEqual(data["coverage"]["one"]["negative_ap1"], .075)
        for look in data["looks"].values():
            for key in ("neutral", "signed", "chromatic"):
                self.assertEqual(look["curves"][key]["x"][0], -20.)
            self.assertNotIn("merged_black_level", look["derivatives"]["tone"])
            self.assertIn("merged_black_level", look["derivatives"]["black"])
            self.assertNotIn("toning_shadows_a", look["derivatives"]["black"])
            self.assertIn("toning_shadows_a", look["derivatives"]["toning"])
        self.assertLess(data["looks"]["reset"]["geometry"]["peak_curvature"], 1.e-9)
        self.assertAlmostEqual(data["looks"]["one"]["curves"]["black"]["y"][0], controls["merged_black_level"])
        for key, result in data["compensation"].items():
            row = result["one"]
            self.assertTrue(row["reachable"])
            self.assertGreaterEqual(row["compensated_rms"], 0.)
            # Only the segment below the moved knot is allowed to change.
            raised = sh.design(key)
            pair = dict(zip(("toning_shadows_a", "toning_shadows_b"), row["pair"], strict=True))
            original = sh.trace(d, sh.parameters(d, controls), _PIXELS)
            moved = sh.trace(raised, sh.parameters(raised, controls | pair), _PIXELS)
            above = np.abs(original["black"][:, 0]) >= raised.layout[3]
            self.assertTrue(above.any())
            np.testing.assert_allclose(np.asarray(moved["toning"])[above],
                                       np.asarray(original["toning"])[above], atol=1.e-10)
        self.assertEqual(set(data["compensation"]), {"s12", "s10", "s9p5", "s8", "s7"})

    def test_frozen_settings_and_folded_controls(self):
        fits = sh.frozen()["model"]["fits"]
        samples = {row["grade"]: (_PIXELS, _WEIGHTS) for row in fits}
        data = probes.measure(sh.design("current"), fits, samples)
        self.assertEqual(len(data["coverage"]), 9)
        self.assertEqual(set(data["looks"]), samples.keys() | {"reset", "mixed"})
        json.dumps(data, allow_nan=False)
        for key in ("d25+m8", "toe+disabled", "auto-position", "auto-tangent"):
            with self.subTest(key=key):
                d = sh.design(key)
                theta = sh.parameters(d, sh.mixed(d))
                stats, _ = probes._geometry(sh.curve(d, theta))
                self.assertGreater(stats["minimum_slope"], 0.)
                self.assertEqual(len(stats["source"]), 4 if d.tone == "toe" else 5)
                names = list(d.limits.keys() & (set(probes._LIGHT) | set(probes._TINT)))
                settings, gaps = probes._perturb(d, sh.mixed(d), names)
                self.assertEqual(len(settings), 2 * len(names))
                self.assertTrue(np.all(gaps > 0.))

    def test_tint_coefficient_and_peak(self):
        d = sh.design("current")
        x, y = probes._tint_curve(d)
        np.testing.assert_allclose(y[::-1], y)
        self.assertEqual(y[x == 0.].item(), 0.)
        self.assertEqual(y[x == d.layout[3]].item(), 1.)
        self.assertEqual(y[x == d.layout[4]].item(), 0.)
        for key in ("current", "m8", "disabled"):
            with self.subTest(key=key):
                d = sh.design(key)
                name = sh.SHADOWS[0] if d.tint == "pairs" else sh.LOW_TINT[0]
                theta = sh.parameters(d, {name: 1.})
                x, y = probes._tint_curve(d)
                points = jnp.zeros((len(x), 3)).at[:, 0].set(x)
                knots = jnp.array([0., *d.layout[3:6], 100., d.layout[6]])
                moved = d.tint_curve(jnp.asarray(theta), points, knots, False)
                np.testing.assert_allclose(moved[:, 1], y, atol=1.e-12)
