"""Two independently editable T17 highlight anchors with the same B26 OpenDRT view."""
from dataclasses import replace
from itertools import product
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_order_knots, alt_tone, b02_tone, b25_model
from color_tools.perceptual_grade_lut_fit import b26_anchor_model as model, b26_model, b26_view, control_landmarks


INPUTS = [9, 10, 11, model.PEAK]
SCENE = jnp.array([[0., 0., 0.], [.18, .18, .18], [.1, .2, .4], [1., 1., 1.], [2., 3., 1.],
                   [4., 7., 8.], [30., 4., 12.], [-.3, .5, 1.], [1., -2., 4.]])


class AnchorTests(unittest.TestCase):
    def setUp(self):
        base = b26_model.design_from(b25_model.design(), "precision")
        locations = list(base.locations)
        locations[7] = control_landmarks.neutral(203. * 2.**.5)
        self.single = replace(base, locations=tuple(locations))
        self.dual = model.dual_design(self.single)
        self.target = alt_order_knots.knots(locations)[0]

    def test_reset_and_grade_budget(self):
        d = self.dual
        self.assertEqual(d, model.Design.read(d.fields()))
        self.assertGreater(model.PEAK, 0)
        self.assertEqual(d.reset[model.PEAK], 1000.)
        self.assertAlmostEqual(d.reset[11], 203. * 2.**.5)
        self.assertEqual(d.locations, self.single.locations)
        for mode, count in (("xyz", 61), ("aces", 64)):
            self.assertEqual(d.mask(mode).sum(), count)
            self.assertEqual(np.flatnonzero(d.mask(mode) ^ self.single.mask(mode)).tolist(), [model.PEAK])
            theta = model.decode(d.origin, d.mask(mode), d)
            np.testing.assert_allclose(theta, d.reset, rtol=0., atol=1.e-10)
            controls = model.controls(d, theta, mode)
            self.assertEqual(len(controls["grade"]), 61)
            self.assertAlmostEqual(controls["grade"]["input_peak_ev"], 0.)
            self.assertEqual(controls["output"] is None, mode == "xyz")
        _, _, rates, slopes = model.prepare(d.reset, self.target, d)
        np.testing.assert_allclose(rates, 1., atol=1.e-12)
        np.testing.assert_allclose(slopes, 1., atol=1.e-12)
        np.testing.assert_allclose(model.grade(d.reset, SCENE, design=d), SCENE, rtol=1.e-8, atol=1.e-9)
        with self.assertRaises(ValueError):
            replace(d, peak_nits=287.)

    def test_independent_source_ev_and_ordered_limits(self):
        d = self.dual
        for high, peak in ((.5, 0.), (0., -.5), (-.25, 1.5)):
            ev = np.array([-.25, .1, high, peak])
            z = d.origin.copy()
            z[INPUTS] = d.input_units(ev)
            theta = model.decode(z, d.mask("xyz"), d)
            np.testing.assert_allclose(np.log2(np.asarray(theta)[INPUTS] / d.reset[INPUTS]), ev, atol=1.e-12)
            published = model.controls(d, theta, "xyz")["grade"]
            self.assertAlmostEqual(published["input_highlights_ev"], high)
            self.assertAlmostEqual(published["input_peak_ev"], peak)
            self.assertTrue(np.all(d.travel(theta) > 0.))
            self.assertTrue(np.all(model.peak_travel(d, theta) > 0.))
        for high, peak in product((0., .5, 1.), (0., .5, 1.)):
            z = d.origin.copy()
            z[[11, model.PEAK]] = high, peak
            theta = model.decode(z, d.mask("xyz"), d)
            a, b = np.asarray(theta)[[11, model.PEAK]]
            self.assertGreaterEqual(a, 203.6 - 1.e-10)
            self.assertLessEqual(b, 10000. + 1.e-10)
            self.assertGreaterEqual(control_landmarks.neutral(b) - control_landmarks.neutral(a), .1 - 1.e-10)
            if high == 0.:
                self.assertAlmostEqual(a, 203.6)
            if high == 1. or peak == 1.:
                self.assertAlmostEqual(b, 10000.)
                self.assertAlmostEqual(model.peak_travel(d, theta)[1], 0.)
            if high == 1. or peak == 0.:
                self.assertAlmostEqual(d.travel(theta)[2, 1], 0.)
                self.assertAlmostEqual(model.peak_travel(d, theta)[0], 0.)
            curve = model.prepare(theta, self.target, d)
            self.assertTrue(np.all(np.diff(curve[0]) > 0.))
            self.assertTrue(np.all(curve[3] > 0.))

    def test_t17_tangents_pchip_and_exact_rational_inverse(self):
        d = self.dual
        theta = d.reset.copy()
        theta[INPUTS] *= np.exp2([-.5, .15, .55, -.25])
        theta[[alt_tone.SHADOW, alt_tone.FIT]] = .75, -.4
        curve = model.prepare(theta, self.target, d)
        x, y, rates, slopes = curve
        self.assertEqual(len(x), 6)
        self.assertAlmostEqual(y[-1], control_landmarks.neutral(1000.))
        single = model.prepare(theta, self.target, self.single)
        np.testing.assert_allclose(slopes[:-2], single[3][:-1], atol=1.e-12)
        self.assertAlmostEqual(slopes[3], np.sqrt(rates[2] * rates[3]))
        a, b = np.diff(x)[-2:]
        expected = 3. * (a + b) / ((a + 2. * b) / rates[-2] + (2. * a + b) / rates[-1])
        self.assertAlmostEqual(slopes[-2], expected)
        self.assertEqual(slopes[-1], rates[-1])
        np.testing.assert_allclose(b02_tone.remap(x, curve, 12), y, atol=1.e-12)
        h = jnp.linspace(0., 4. * x[-1], 1025)
        out = b02_tone.remap(h, curve, 12)
        self.assertTrue(np.all(np.diff(out) > 0.))
        self.assertAlmostEqual(out[-1], y[-1] + (h[-1] - x[-1]) * rates[-1])
        np.testing.assert_allclose(b02_tone.remap(out, curve, 12, inverse=True), h, atol=1.e-10, rtol=1.e-10)

    def test_open_roundtrip_and_peak_response(self):
        d = self.dual
        z = d.origin.copy()
        z[INPUTS] = d.input_units([.25, -.1, .6, .9])
        z[list(d.regional_indices)] = [.42, .62]
        theta = model.decode(z, d.mask("xyz"), d)
        opened = model.grade(theta, SCENE, design=d)
        rebuilt = model.grade(theta, opened, design=d, inverse=True)
        np.testing.assert_allclose(rebuilt, SCENE, rtol=1.e-5, atol=3.e-6)
        with self.assertRaises(ValueError):
            model.grade(theta, SCENE, design=d, inverse=True, display=True)

        def slope(peak):
            curve = model.prepare(theta.at[model.PEAK].set(peak), self.target, d)
            return b02_tone.remap(jnp.array([500.]), curve, 12)[0]
        derivative = jax.grad(slope)(theta[model.PEAK])
        self.assertTrue(np.isfinite(derivative))
        self.assertLess(derivative, 0.)

    def test_single_matches_b26_and_view(self):
        d = self.single
        z = d.origin.copy()
        z[9:12] += [.015, -.045, .05]
        z[list(d.regional_indices)] = [.42, .65]
        z[b25_model.STRENGTH] = .45
        for mode in ("xyz", "aces"):
            theta = model.decode(z, d.mask(mode), d)
            expected = b26_view.decode(z, d.mask(mode), d)
            np.testing.assert_array_equal(theta, expected)
            self.assertEqual(model.controls(d, theta, mode), b26_view.controls(d, expected, mode))
            actual = model.render(theta, SCENE, mode=mode, design=d)
            prior = b26_view.render(expected, SCENE, mode=mode, design=d)
            np.testing.assert_allclose(actual, prior, rtol=1.e-12, atol=1.e-12)
        np.testing.assert_allclose(model.render_ap1(theta, SCENE, design=d),
                                   b26_view.render_ap1(theta, SCENE, design=d), atol=1.e-12)

    def test_identity_tone_preserves_other_stages_and_display(self):
        z = self.single.origin.copy()
        z[list(self.single.regional_indices)] = [.42, .65]
        z[b25_model.STRENGTH] = .45
        z[b25_model.DENSITY] = .63
        z[b26_model.app.CONTRAST] = .56
        z[b26_model.EV] += np.linspace(-.03, .03, 6)
        single = model.decode(z, self.single.mask("aces"), self.single)
        z[INPUTS] = self.dual.origin[INPUTS]
        dual = model.decode(z, self.dual.mask("aces"), self.dual)
        for mode in ("xyz", "aces"):
            actual = model.render(dual, SCENE, mode=mode, design=self.dual)
            prior = b26_view.render(single, SCENE, mode=mode, design=self.single)
            np.testing.assert_allclose(actual, prior, rtol=1.e-9, atol=1.e-9)
