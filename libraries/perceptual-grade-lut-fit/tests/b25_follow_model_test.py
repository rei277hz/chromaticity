"""The B25 Follow variant keeps T17, signed H–K, and B22 Output intact."""
from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_black, alt_tone, alt_toning, b02_tone, b15_model
from color_tools.perceptual_grade_lut_fit import b25_follow_model as model, b25_model
from color_tools.perceptual_grade_lut_fit import control_appearance, control_toning


_SCENE = np.array([[0., 0., 0.], [.02, .05, .075], [.18, .06, .08], [-.12, .34, .57],
                   [-.18, -.032, -.19], [1., .55, .08], [3., 2., 1.]])
_CHART = jnp.array([[0., 0., 0.], [0., -1., 1.], [-5., 1., 1.], [9., .12, -.5],
                    [50., 70., 110.], [-160., 2., 12.], [190., .25, .33]])


def settings(d):
    z = d.origin.copy()
    z[9:12] = d.input_units(np.array([-1.1, .7, -.15]))
    z[[alt_tone.SHADOW, alt_tone.FIT]] = .67, .43
    z[alt_toning.PAIRS] = np.linspace(.49, .512, 10).reshape(5, 2)
    z[alt_black.LEVEL] = .045
    z[control_appearance.CONTRAST] += .08
    z[model.OUTPUT] = .6, .5, .7
    return z


class FollowTests(unittest.TestCase):
    def test_contract_and_reset(self):
        parent = replace(b25_model.design(), regional_peak=130.)
        d = model.design_from(parent)
        self.assertEqual(d.regional_peak, parent.regional_peak)
        self.assertEqual(d, model.Design.read(d.fields()))
        self.assertEqual(d.fields(), dict(parent.fields(), follow="stronger"))
        with self.assertRaises(ValueError):
            model.Design.read(parent.fields())
        for mode, count in (("xyz", 59), ("aces", 62)):
            active = d.mask(mode)
            self.assertEqual(active.sum(), count)
            self.assertTrue(active[model.FOLLOW])
            self.assertFalse(active[model.HIGHLIGHT])
            np.testing.assert_allclose(model.decode(d.origin, active, d), d.reset, atol=1.e-10)
            z = d.origin.copy()
            z[model.HIGHLIGHT] = 1.
            for u in (0., .5, 1.):
                z[model.FOLLOW] = u
                theta = model.decode(z, active, d)
                self.assertEqual(theta[model.FOLLOW], 2. * u - 1.)
                self.assertEqual(theta[model.HIGHLIGHT], 0.)
                controls = model.controls(d, theta, mode)
                self.assertEqual(controls["grade"]["color_follows_contrast"], 2. * u - 1.)
                self.assertNotIn("shadow_saturation", controls["grade"])
                self.assertNotIn("highlight_saturation", controls["grade"])

    def test_zero_follow_agrees_with_neutral_regional_controls(self):
        parent = b25_model.design()
        d = model.design_from(parent)
        z = settings(d)
        for mode in ("xyz", "aces"):
            theta = model.decode(z, d.mask(mode), d)
            original = b25_model.decode(z, parent.mask(mode), parent)
            np.testing.assert_allclose(theta, original, atol=1.e-13)
            np.testing.assert_allclose(model.grade(theta, _SCENE, design=d, display=mode == "aces"),
                                       b25_model.grade(original, _SCENE, design=parent, display=mode == "aces"),
                                       atol=1.e-11, rtol=1.e-11)
        np.testing.assert_array_equal(d.finish_chart(theta, _CHART, None),
                                      parent.finish_chart(theta, _CHART, None))
        with self.assertRaisesRegex(ValueError, "inverse"):
            model.grade(theta, _SCENE, design=d, display=True, inverse=True)

    def test_law_matches_local_t17_elasticity(self):
        d = model.design()
        z = settings(d)
        z[model.FOLLOW] = .91
        theta = model.decode(z, d.mask("xyz"), d)
        prepared = model.prepare(theta, design=d)
        h = jnp.array([0., .01, 5., 25., 70., 105., 200.])
        f = lambda x: b15_model.remap(x, prepared)
        y = f(h)
        # A symmetric log-input perturbation measures the native dlog(f)/dlog(x).
        step = 1.e-5
        e = jnp.r_[1., (jnp.log(f(h[1:] * np.exp(step))) - jnp.log(f(h[1:] * np.exp(-step)))) / (2. * step)]
        g = jnp.exp2(theta[model.FOLLOW] * (e**2 - 1.) / (e**2 + 1.))
        np.testing.assert_allclose(model.follow_gain_at_output(y, theta, prepared), g, atol=5.e-9, rtol=5.e-9)

        toned = b02_tone.apply(theta, _CHART, prepared, 12)
        h = control_toning.brightness(_CHART)
        y, tangent = jax.jvp(f, (h,), (h,))
        e = jnp.where(h == 0., 1., tangent / jnp.where(y > 0., y, 1.))
        expected = control_appearance.follow(toned, e, theta, "stronger")
        actual = model.apply_tone_follow(theta, _CHART, prepared)
        np.testing.assert_allclose(actual, expected, atol=1.e-11, rtol=1.e-11)
        np.testing.assert_allclose(model.apply_follow(toned, theta, prepared), expected, atol=1.e-11, rtol=1.e-11)
        np.testing.assert_allclose(control_toning.brightness(actual), control_toning.brightness(toned), atol=1.e-12)
        np.testing.assert_array_equal(jnp.sign(actual[:, 0]), jnp.sign(_CHART[:, 0]))

    def test_signed_round_trip_and_follow_derivative(self):
        d = model.design()
        z = settings(d)
        active = d.mask("xyz")
        for limit in (0., 1.):
            z[model.FOLLOW] = limit
            theta = model.decode(z, active, d)
            prepared = model.prepare(theta, design=d)
            toned = model.apply_tone_follow(theta, _CHART, prepared)
            np.testing.assert_allclose(model.apply_tone_follow(theta, toned, prepared, inverse=True), _CHART,
                                       atol=1.e-11, rtol=1.e-11)
            opened = model.grade(theta, _SCENE, design=d)
            recovered = model.grade(theta, opened, design=d, inverse=True)
            np.testing.assert_allclose(recovered, _SCENE, atol=1.e-9, rtol=1.e-9)

        def follow_projection(unit):
            theta = model.decode(jnp.asarray(z).at[model.FOLLOW].set(unit), active, d)
            rgb = model.grade(theta, _SCENE, design=d)
            return jnp.sum(rgb * jnp.array([1., -.3, .4]))

        slope = jax.grad(follow_projection)(.5)
        step = 1.e-5
        reference = (follow_projection(.5 + step) - follow_projection(.5 - step)) / (2. * step)
        self.assertGreater(abs(slope), 1.e-4)
        np.testing.assert_allclose(slope, reference, atol=1.e-8, rtol=1.e-6)
