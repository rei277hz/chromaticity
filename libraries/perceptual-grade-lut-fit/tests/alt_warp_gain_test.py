"""Exposure and Density interpolation at resets, extreme presets and every knot."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_warp as prior, alt_warp_gain as law


def settings():
    a = np.zeros((6, 5))
    a[:, 0] = [-.5, .5, .25, -.2, -.45, .4]
    a[:, 1] = [-95., 150., 0., 90., 130., -90.]
    a[:, 3] = [1., -1., -.65, .88, 0., 1.]
    return jnp.asarray(a)


class GainTest(unittest.TestCase):
    def test_legacy_and_combinations(self):
        i = jnp.arange(6)
        t = jnp.linspace(.05, .91, 6)
        a = settings()
        self.assertEqual(len(set(law.INITIAL)), 18)
        for options in [(), *((key,) for key in prior.OPTIONS)]:
            np.testing.assert_array_equal(law.shape(options, a, i, t), prior.shape(options, a, i, t))
            np.testing.assert_array_equal(law.bell(options, t), prior._bell(options, t))
        self.assertFalse(law.compatible(("density-log-linear", "density-linear")))
        self.assertFalse(law.compatible(("bell-narrow", "density-knots-linear")))
        self.assertFalse(law.compatible(("density-knots-gain", "density-multiply")))
        self.assertFalse(law.compatible(("exposure-cosine", "exposure-smooth")))
        for options in [("exposure-2", "exposure-factor-linear", "density-knots-gain"),
                        ("density-cubic", "bell-smooth", "density-multiply"),
                        ("density-harmonic", "bell-broad", "density-multiply")]:
            self.assertTrue(law.compatible(options))
            self.assertTrue(np.isfinite(law.shape(options, a, i, t)).all())

    def test_extremes_and_periodic_knots(self):
        a = settings()
        i = jnp.arange(6)[:, None]
        j = (i + 1) % 6
        t = jnp.linspace(0., 1., 241)[None, :]
        g = 1. + .01 * a[:, 1]
        for options in law.INITIAL:
            with self.subTest(options=options):
                self.assertTrue(law.compatible(options))
                gain, ev = map(np.asarray, law.shape(options, a, i, t))
                init = law.shape(options, jnp.zeros_like(a), i, t)
                np.testing.assert_array_equal(init[0], 1.)
                np.testing.assert_array_equal(init[1], 0.)
                self.assertTrue(np.all((gain >= .025 - 1.e-13) & (gain <= 5. + 1.e-13)))
                self.assertTrue(np.all(ev >= np.minimum(a[i, 0], a[j, 0]) - 1.e-13))
                self.assertTrue(np.all(ev <= np.maximum(a[i, 0], a[j, 0]) + 1.e-13))
                for values, expected in ((gain, g), (ev, a[:, 0])):
                    np.testing.assert_allclose(values[:, 0], expected, atol=1.e-12)
                    np.testing.assert_allclose(values[:, -1], np.roll(expected, -1), atol=1.e-12)
                bell = np.asarray(law.bell(options, t)).ravel()
                np.testing.assert_allclose(bell[[0, 120, 240]], [0., 1., 0.])
                np.testing.assert_allclose(bell, bell[::-1], atol=1.e-13)
                self.assertTrue(np.all(np.diff(bell[:121]) >= 0.))

    def test_factor_midpoints_and_real_density_knots(self):
        a = settings()
        for kernel in ("linear", "smooth"):
            options = ("exposure-factor-" + kernel, "exposure-2")
            _, ev = law.shape(options, a, 0, .5)
            self.assertAlmostEqual(float(ev), np.log2((.25 + 4.) / 2.))
        for options in [("density-harmonic",), ("density-harmonic-smooth",)]:
            gain, _ = law.shape(options, a, 0, .5)
            self.assertAlmostEqual(float(gain), 2. / (1. / .05 + 1. / 2.5) * 2.)
        i, t = jnp.arange(6)[:, None], jnp.linspace(0., 1., 201)[None, :]
        g = 1. + .01 * a[:, 1]
        midpoint = jnp.sqrt(g * jnp.roll(g, -1)) * jnp.exp2(a[:, 3])
        for key in law._KNOTS:
            with self.subTest(key=key):
                gain, _ = law.shape((key,), a, i, t)
                np.testing.assert_allclose(gain[:, 100], midpoint)
                for side in [gain[:, :101], gain[:, 100:]]:
                    movement = np.diff(side, axis=1)
                    self.assertTrue(np.all(movement * (side[:, -1:] - side[:, :1]) >= -1.e-12))
                isolated = jnp.zeros_like(a).at[0, 3].set(1.)
                gain, _ = law.shape((key,), isolated, 0, t)
                np.testing.assert_allclose(jnp.log2(gain), law.bell((key,), t), atol=1.e-12)

    def test_gradients(self):
        i = jnp.arange(6)
        t = jnp.linspace(.13, .88, 6)
        direction = jnp.linspace(-1.e-6, 1.e-6, 30).reshape(6, 5)
        for options in law.INITIAL:
            with self.subTest(options=options):
                def objective(a):
                    g, ev = law.shape(options, a, i, t)
                    return (g + ev).sum()
                a = settings()
                derivative = jax.grad(objective)
                self.assertTrue(np.isfinite(derivative(jnp.zeros_like(a))).all())
                exact = jnp.sum(derivative(a) * direction)
                difference = .5 * (objective(a + direction) - objective(a - direction))
                np.testing.assert_allclose(exact, difference, rtol=1.e-5, atol=1.e-10)
