"""Fixed and linked AP1 deficit controls, comparison to the ACES parameterized curve."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_output, alt_output_controls as model, ap1_guard, control_hue,
)


def settings(options, values=None, mode="aces"):
    base = control_hue.BASELINE
    names, reset, active = list(base.names()), base.reset.copy(), base.mask(mode)
    model.configure(options, names, reset, active)
    z = base.origin.copy()
    if values is not None:
        z[alt_output._OUTPUT] = values
    model.start(options, z, values is None)
    theta = control_hue.decode(z, active, base)
    theta = model.decode(options, jnp.asarray(z), jnp.where(active, theta, reset))
    return theta, reset, active, names, z


class OutputControlsTest(unittest.TestCase):
    def test_catalog_masks_and_origin(self):
        self.assertEqual(len(model.INITIAL), 10)
        self.assertEqual(model.DIAGNOSTIC, ("hard-clip",))
        self.assertFalse(model.compatible(("rgc-master-one", "rgc-pair-half")))
        for options in model.INITIAL:
            with self.subTest(options=options):
                self.assertTrue(model.compatible(options))
                count = {"master": 1, "pair": 2, "cmy": 3}.get(options[0].split("-")[1], 0)
                for mode in ("xyz", "aces"):
                    theta, reset, active, names, _ = settings(options, mode=mode)
                    self.assertEqual(len(set(names)), len(names))
                    self.assertEqual(active[alt_output._OUTPUT].sum(), count if mode == "aces" else 0)
                    np.testing.assert_allclose(theta, reset, atol=1.e-11)
                    np.testing.assert_array_equal(theta[~active], reset[~active])
                if count:
                    rgb = jnp.array([[.01, -.03, .8], [-1., -2., -3.]])
                    np.testing.assert_array_equal(model.compress(options, theta, rgb), jnp.maximum(rgb, 0.))

    def test_preset_parameters_and_endpoints(self):
        # Independent ACES distance formula. Clamp at zero to keep AP1 valid.
        threshold = np.array([.815, .803, .880])
        limit = np.array([1.147, 1.264, 1.312])
        for key, p in (("rgc-preset", 1.2), ("rgc-fixed-half", .5), ("rgc-fixed-one", 1.)):
            options = (key,)
            theta = settings(options)[0]
            for i in range(3):
                t, r = threshold[i], limit[i]
                d = np.r_[np.linspace(0., 2., 301), t, r]
                rgb = np.ones((len(d), 3))
                rgb[:, i] = 1. - d
                scale = (r - t) / (((r - t) / (1. - t))**p - 1.)**(1. / p)
                curve = t + (d - t) / (1. + (np.maximum(d - t, 0.) / scale)**p)**(1. / p)
                expected = np.maximum(1. - np.where(d > t, curve, d), 0.)
                actual = model.compress(options, theta, jnp.asarray(rgb))
                np.testing.assert_allclose(actual[:, i], expected, atol=1.e-13)
                np.testing.assert_array_equal(np.delete(actual, i, axis=1), np.ones((len(d), 2)))

    def test_linked_controls_and_gradients(self):
        rgb = jnp.array([[1., -.01, .02], [.01, .8, .08], [-.02, .03, .7], [0., 0., 0.], [-1., -2., -3.]])
        points = jnp.array([[0., 0., 0.], [10., 8., 0.], [-10., -12., 5.]])
        draw = [.5, .6, .7, .2, .3, .4, .8]
        for options in ((), *model.INITIAL):
            with self.subTest(options=options):
                theta, _, active, _, z = settings(options, draw)
                self.assertTrue(np.all((0. <= z) & (z <= 1.)))
                t, l, p = model.parameters(options, theta)
                expected = ap1_guard.compress(rgb, t, l, p)
                y = model.compress(options, theta, rgb)
                np.testing.assert_allclose(y, expected, atol=1.e-13)
                self.assertTrue(np.all(y >= 0.))
                if options and "pair" in options[0]:
                    np.testing.assert_allclose(t, .6)
                    np.testing.assert_allclose(l, 1.3)
                if options and any(k in options[0] for k in ("master", "cmy")):
                    preset = theta.at[alt_output._L].set(1.)
                    fixed = (options[0].replace("master", "fixed").replace("cmy", "fixed"),)
                    np.testing.assert_allclose(model.compress(options, preset, rgb),
                                               model.compress(fixed, theta, rgb), atol=1.e-13)
                if "hard-clip" in options:
                    np.testing.assert_array_equal(y, jnp.maximum(rgb, 0.))
                record = model.screen(options, theta, points)
                self.assertTrue(record["passed"], record)
                self.assertEqual(len(model.curves(options, theta)), 3)
                grad = jax.grad(lambda v: model.compress(options, v, rgb).sum())(theta)
                self.assertTrue(np.isfinite(grad).all())
                if options:
                    moving = active[alt_output._OUTPUT]
                    self.assertTrue(np.all(grad[alt_output._OUTPUT][moving] != 0.))
                    np.testing.assert_array_equal(grad[alt_output._OUTPUT][~moving], 0.)
                for edge in (0., 1.):
                    endpoint = settings(options, [edge] * 7)[0]
                    t, l, _ = model.parameters(options, endpoint)
                    self.assertTrue(np.all(t >= 0.) and np.all(t <= 1.))
                    self.assertTrue(np.all(l >= 1.) and np.all(l <= 2.))
                    self.assertTrue(np.isfinite(model.apply(options, endpoint, points)).all())
