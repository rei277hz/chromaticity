"""White Contrast changes only the common tangent at the fixed T17 White knot."""
from dataclasses import replace
from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_order_knots, alt_tone, b02_tone, b25_model
from color_tools.perceptual_grade_lut_fit import b26_anchors, b26_frozen, b26_model, b26_view
from color_tools.perceptual_grade_lut_fit import b26_white as model, control_landmarks


SCENE = jnp.array([[0., 0., 0.], [.18, .18, .18], [.65, .65, .65], [1., 1., 1.], [2., 2., 2.],
                   [.02, .1, 4.], [9., .3, 1.], [1., 30., 3.], [-.3, .5, 1.], [1., -2., 4.]])


class WhiteContrastTests(TestCase):
    @classmethod
    def setUpClass(cls):
        base = b26_frozen.design()
        locations = list(base.locations)
        for i, ev in ((3, -4.25), (7, .5), (8, 2.5)):
            locations[i] = float(control_landmarks.neutral(203. * 2.**ev))
        row = dict(design=replace(base, locations=tuple(locations)).fields(), budget=[4, 500], inputs=[])
        reference = dict(selected=b26_anchors.SOURCE, view=b26_view.VIEW, inputs=[],
                         models={b26_anchors.SOURCE: row})
        cls.layouts = b26_anchors.layouts(reference)
        cls.single = b26_anchors.design(cls.layouts["next"][16])
        cls.d = model.design(model.entry(cls.layouts, 28))
        cls.target = alt_order_knots.knots(cls.d.locations)[0]

    def test_all_six_matched_layouts_and_control_budget(self):
        self.assertEqual(model.VIEW, b26_view.VIEW)
        for index in range(24, 30):
            entry = model.entry(self.layouts, index)
            original = self.layouts["next"][index - 12]
            self.assertTrue(entry["white"])
            self.assertFalse(entry["dual"])
            self.assertEqual(entry["index"], index)
            self.assertEqual(entry["tone_nits"], 1000.)
            d = model.design(entry)
            self.assertEqual(d.fields(), dict(original["design"], white_contrast=True))
            self.assertEqual(d, model.Design.read(d.fields()))
            self.assertAlmostEqual(d.reset[11], 1000.)
            self.assertEqual(d.origin[model.CONTRAST], .5)
            self.assertEqual(d.reset[model.CONTRAST], 0.)
        d = self.d
        for mode, count in (("xyz", 61), ("aces", 64)):
            self.assertEqual(d.mask(mode).sum(), count)
            self.assertEqual(np.flatnonzero(d.mask(mode) ^ self.single.mask(mode)).tolist(), [model.CONTRAST])
            theta = model.decode(d.origin, d.mask(mode), d)
            np.testing.assert_allclose(theta, d.reset, rtol=0., atol=1.e-10)
            controls = model.controls(d, theta, mode)
            self.assertEqual(len(controls["grade"]), 61)
            self.assertEqual(controls["grade"]["white_contrast"], 0.)
            self.assertEqual(controls["output"] is None, mode == "xyz")
        np.testing.assert_allclose(model.grade(d.reset, SCENE, design=d), SCENE, rtol=1.e-8, atol=1.e-9)

    def test_reject_nonmatching_designs(self):
        for index in (23, 30):
            with self.assertRaises(ValueError):
                model.entry(self.layouts, index)
        entry = model.entry(self.layouts, 28)
        for changed in (dict(white=False), dict(dual=True), dict(legal=False)):
            with self.assertRaises(ValueError):
                model.design(dict(entry, **changed))
        other = self.layouts["next"][1]["design"]
        with self.assertRaises(ValueError):
            model.design(dict(entry, design=dict(other, white_contrast=True)))

    def edits(self):
        z = self.d.origin.copy()
        z[9:12] = self.d.input_units([.25, -.3, .5])
        z[[alt_tone.SHADOW, alt_tone.FIT]] = .63, .4
        z[list(self.d.regional_indices)] = .38, .67
        z[[b26_model.app.PIVOT, b26_model.app.CONTRAST]] = .63, .39
        z[b26_model.EV] += np.linspace(-.03, .03, 6)
        z[b25_model.OUTPUT] = .65, .47, .63
        return z

    def test_zero_matches_original_open_and_opendrt_with_other_edits(self):
        z = self.edits()
        for mode in ("xyz", "aces"):
            theta = model.decode(z, self.d.mask(mode), self.d)
            prior = b26_view.decode(z, self.single.mask(mode), self.single)
            np.testing.assert_array_equal(theta, prior)
            for actual, expected in zip(model.prepare(theta, self.target, self.d),
                                        b26_model.prepare(prior, self.target, self.single), strict=True):
                np.testing.assert_array_equal(actual, expected)
            controls = model.controls(self.d, theta, mode)
            self.assertEqual(controls["grade"].pop("white_contrast"), 0.)
            self.assertEqual(controls, b26_view.controls(self.single, prior, mode))
            expected = b26_view.render(prior, SCENE, mode=mode, design=self.single)
            actual = model.render(theta, SCENE, mode=mode, design=self.d)
            np.testing.assert_allclose(actual, expected, rtol=1.e-11, atol=1.e-11)
        np.testing.assert_allclose(model.render_ap1(theta, SCENE, design=self.d),
                                   b26_view.render_ap1(prior, SCENE, design=self.single), rtol=1.e-11, atol=1.e-11)

    def test_extremes_change_only_white_tangent_and_preserve_inverse(self):
        d = self.d
        z = self.edits()
        baseline = model.decode(z, d.mask("xyz"), d)
        original = b26_model.prepare(baseline, self.target, self.single)
        samples = jnp.linspace(0., 3. * original[0][-1], 2049)
        for unit, stops in ((0., -3.), (1., 3.)):
            z[model.CONTRAST] = unit
            theta = model.decode(z, d.mask("xyz"), d)
            self.assertEqual(model.controls(d, theta, "xyz")["grade"]["white_contrast"], stops)
            np.testing.assert_array_equal(theta, baseline.at[model.CONTRAST].set(stops))
            curve = model.prepare(theta, self.target, d)
            x, y, rates, slopes = curve
            for actual, expected in zip(curve[:3], original[:3], strict=True):
                np.testing.assert_array_equal(actual, expected)
            np.testing.assert_allclose(slopes, original[3].at[3].multiply(2.**stops), rtol=1.e-13)
            self.assertAlmostEqual(slopes[3], np.sqrt(rates[2] * rates[3]) * 2.**stops)
            self.assertTrue(np.all(slopes > 0.))
            np.testing.assert_allclose(b02_tone.remap(x, curve, 12), y, rtol=0., atol=1.e-11)
            out = b02_tone.remap(samples, curve, 12)
            self.assertTrue(np.all(np.diff(out) > 0.))
            np.testing.assert_allclose(b02_tone.remap(out, curve, 12, inverse=True), samples,
                                       atol=1.e-10, rtol=1.e-10)
            # Both intervals adjacent to White must approach the same edited derivative.
            offsets = jnp.array([-1.e-7, 1.e-7])
            sides = (b02_tone.remap(x[3] + offsets, curve, 12) - y[3]) / offsets
            np.testing.assert_allclose(sides, slopes[3], rtol=3.e-6, atol=3.e-7)
            opened = model.grade(theta, SCENE, design=d)
            rebuilt = model.grade(theta, opened, design=d, inverse=True)
            np.testing.assert_allclose(rebuilt, SCENE, rtol=1.e-5, atol=3.e-6)
        with self.assertRaises(ValueError):
            model.grade(theta, SCENE, design=d, inverse=True, display=True)

    def test_gradient_at_reset_is_local_and_has_the_expected_sign(self):
        d = self.d
        x = self.target
        samples = jnp.r_[.5 * (x[:-1] + x[1:]), 2. * x[-1]]

        def response(unit):
            z = jnp.asarray(d.origin).at[model.CONTRAST].set(unit)
            theta = model.decode(z, d.mask("xyz"), d)
            return b02_tone.remap(samples, model.prepare(theta, x, d), 12)

        gradient = jax.jacrev(response)(.5)
        self.assertTrue(np.isfinite(gradient).all())
        self.assertLess(gradient[2], 0.)
        self.assertGreater(gradient[3], 0.)
        np.testing.assert_allclose(np.asarray(gradient)[[0, 1, 4]], 0., atol=1.e-12)
        h = 1.e-5
        np.testing.assert_allclose(gradient, (response(.5 + h) - response(.5 - h)) / (2. * h),
                                   rtol=1.e-7, atol=1.e-8)
