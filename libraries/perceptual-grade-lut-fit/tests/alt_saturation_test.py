"""Fit masks, monotonicity, inverse recovery and gain semantics of radial controls."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_saturation as model, control_appearance as prior, stages


BASE = prior.Design("extended-strength", "stronger")
A, P = model.A, model.P


def settings(options, unit=None):
    names, reset, mask = list(BASE.names()), BASE.reset.copy(), BASE.mask("aces")
    model.configure(options, names, reset, mask)
    z = BASE.origin.copy()
    model.start(options, z, True)
    if unit is not None:
        z[[A, P]] = unit
    theta = prior.decode(z, mask, BASE)
    theta = model.decode(options, z, jnp.where(mask, theta, reset))
    return theta, names, mask, reset


def samples(j, c):
    return jnp.column_stack((np.broadcast_to(j, c.shape), c, np.zeros_like(c)))


class SaturationTest(unittest.TestCase):
    def test_control_budget_and_starts(self):
        self.assertEqual(len(model.INITIAL), 15)
        self.assertFalse(model.compatible(("sat-gain", "sat-none")))
        points = samples(20., np.arange(200.))
        for key in model.OPTIONS:
            with self.subTest(key=key):
                options = ("comp-off", key)
                self.assertTrue(model.compatible(options))
                theta, names, mask, reset = settings(options)
                self.assertEqual(len(names), len(set(names)))
                count = (0 if key == "sat-none" else 2 if key == "sat-dual" or key.startswith("sat-gain-") else 1)
                self.assertEqual(mask[[A, P]].sum(), count)
                others = np.ones(len(mask), bool)
                others[[A, P]] = False
                np.testing.assert_array_equal(mask[others], BASE.mask("aces")[others])
                np.testing.assert_array_equal(reset[others], BASE.reset[others])
                np.testing.assert_allclose(theta, reset, atol=1.e-11)
                np.testing.assert_allclose(model.radial(options, theta, points), points, atol=1.e-12)
                for side in (0., .2, .7, 1.):
                    z = np.full_like(BASE.origin, side)
                    model.start(options, z, False)
                    self.assertTrue(np.all((z >= 0.) & (z <= 1.)))
                    np.testing.assert_array_equal(z[others], side)

    def test_signed_inverse_and_gradients(self):
        radii = np.r_[0., np.geomspace(1.e-5, 1.e4, 801)]
        levels = np.array([-120., -1., 0., .1, 65., 230.])
        points = jnp.stack([samples(h, radii) for h in levels])
        for options in model.INITIAL:
            with self.subTest(options=options):
                for unit in ((0., 1.), (1., 0.), (.6, .85)):
                    theta, _, active, _ = settings(options, unit)
                    mapped = model.radial(options, theta, points)
                    np.testing.assert_array_equal(mapped[..., 0], points[..., 0])
                    self.assertTrue(np.all(np.diff(mapped[..., 1], axis=-1) > 0.))
                    recovered = model.radial(options, theta, mapped, inverse=True)
                    np.testing.assert_allclose(recovered, points, atol=1.e-9, rtol=1.e-10)
                    grad = jax.grad(lambda v: model.radial(options, v, points).sum())(theta)
                    self.assertTrue(np.isfinite(grad).all())
                    self.assertTrue(np.all(grad[A:P + 1][active[A:P + 1]] != 0.))
                    np.testing.assert_array_equal(grad[~active], 0.)

    def test_fixed_positions_and_uniform_gain(self):
        points = samples(45., np.arange(200.))
        for key, pivot in model._FIXED.items():
            theta = settings((key,), (.8, .1))[0]
            self.assertEqual(model.pivot((key,), theta), pivot)
            np.testing.assert_array_equal(model.radial((key,), theta, points), prior.radial(points, theta, BASE))
        for options in ((), ("comp-off",)):
            theta = settings(options, (.9, .7))[0]
            self.assertEqual(model.pivot(options, theta), theta[P])
            np.testing.assert_array_equal(model.radial(options, theta, points), prior.radial(points, theta, BASE))
        theta = settings(("sat-gain",), (.75, 0.))[0]
        np.testing.assert_array_equal(model.radial(("sat-gain",), theta, points)[:, 1], 2. * points[:, 1])
        both = settings(("sat-gain-contrast",), (.8, .75))[0]
        contrast = settings(("sat-fixed-50",), (.8, .75))[0]
        np.testing.assert_array_equal(model.radial(("sat-gain-contrast",), both, points)[:, 1],
                                      2. * prior.radial(points, contrast, BASE)[:, 1])

    def test_one_sided_and_independent_controls(self):
        p = 100. * stages.chroma_slope.raw_saturation(.5)
        points = samples(100., p * np.array([1.e-8, .5, 1. - 1.e-6, 1., 1. + 1.e-6, 2., 1.e8]))
        low, high, dual = [model.radial((key,), settings((key,), unit)[0], points)[:, 1]
                           for key, unit in (("sat-low", (.75, .5)), ("sat-high", (.25, .5)), ("sat-dual", (.75, .25)))]
        np.testing.assert_allclose(low[3:], points[3:, 1])
        np.testing.assert_allclose(high[:4], points[:4, 1])
        np.testing.assert_allclose(dual, jnp.where(points[:, 1] < p, low, high))
        self.assertAlmostEqual(float(dual[0] / points[0, 1]), 2., places=6)
        self.assertAlmostEqual(float(dual[-1] / points[-1, 1]), .5, places=6)
        self.assertAlmostEqual(float(dual[3]), p)
        np.testing.assert_allclose(np.diff(dual[2:5]) / (p * 1.e-6), 1., atol=2.e-6)

    def test_composed_gradients_and_hue_preservation(self):
        points = jnp.array([[-20., 1., 4.], [0., 0., 0.], [0., -.1, 1.], [100., 140., -5.]])
        for key in ("sat-gain-low", "sat-gain-high", "sat-gain-contrast", "sat-dual"):
            options = ("comp-log", key, "compression-first")
            theta = settings(options, (.35, .68))[0]
            forward = jax.jit(lambda t: model.radial(options, t, points))
            y = forward(theta)
            np.testing.assert_allclose(y[:, 1] * points[:, 2], y[:, 2] * points[:, 1])
            loss = lambda t: jnp.sum(forward(t))
            grad = jax.grad(loss)(theta)
            for index in (A, P):
                step = jnp.zeros_like(theta).at[index].set(1.e-5)
                fd = (loss(theta + step) - loss(theta - step)) / 2.e-5
                np.testing.assert_allclose(grad[index], fd, rtol=1.e-7, atol=1.e-8)
