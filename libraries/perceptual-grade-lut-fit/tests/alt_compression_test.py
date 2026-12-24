"""Signed compression round trips and matched physical starts at the slider limits."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_compression as law, control_hue, stages


Q, K, S = law.Q, law.K, law.S
BASE = control_hue.BASELINE
POWER = {"comp-algebraic": 2., "comp-asinh": 2., "comp-soft": .5, "comp-round": 1.5}


def settings(options, draw=None):
    names, reset, active = list(BASE.names()), BASE.reset.copy(), BASE.mask("xyz")
    law.configure(options, names, reset, active)
    origin = BASE.origin.copy()
    law.start(options, origin, True)
    z = BASE.origin.copy()
    if draw is not None:
        z[Q:S + 1] = draw
    law.start(options, z, False)
    z = np.where(active, z, origin)
    theta = jnp.where(active, control_hue.decode(z, active, BASE), reset)
    return law.decode(options, z, theta), active, reset, names


def chart():
    j, c = np.meshgrid([-250., -65., -.001, 0., .001, 20., 65., 250.], [0., .05, 5., 90., 400.])
    rows = np.stack((j, .6 * c, -.8 * c), axis=-1).reshape(-1, 3)
    return jnp.asarray(np.vstack((rows, np.random.default_rng(13).uniform(-260., 260., (128, 3)))))


class CompressionTest(unittest.TestCase):
    def test_controls_and_starts(self):
        disabled = {
            "comp-knee-zero": {K: 0.}, "comp-knee-low": {K: .25}, "comp-knee-default": {K: .65},
            "comp-slope-zero": {S: 0.}, "comp-strength-only": {K: 0., S: 0.},
            "comp-off": {Q: 0., K: .65, S: 0.},
        }
        self.assertFalse(law.compatible(("comp-log", "comp-off")))
        self.assertTrue(law.compatible(("sat-gain", "comp-log")))
        for (key,) in law.INITIAL:
            with self.subTest(key=key):
                theta, active, reset, names = settings((key,))
                np.testing.assert_allclose(theta, reset, atol=1.e-12)
                fixed = disabled.get(key, {})
                self.assertEqual(set(np.flatnonzero(active != BASE.mask("xyz"))), set(fixed))
                self.assertEqual(names[Q] != BASE.names()[Q], key in POWER)
                draw = (.4, 1., .2)
                theta = settings((key,), draw)[0]
                expected = [(8. * draw[0]) ** POWER.get(key, 1.), .95,
                            (2. * draw[2] - 1.) * stages.chroma_slope.slope_limit(.95)]
                for i in (Q, K, S):
                    self.assertAlmostEqual(float(theta[i]), fixed.get(i, expected[i - Q]))

    def test_signed_limits_and_derivatives(self):
        rows = chart()

        def axis(points, slope):
            h = jnp.abs(points[:, 0])
            f = stages._slope_axis(jnp.where(h > 0., h, 65.), 65., 1.)
            return jnp.where(h > 0., f - slope * stages._chroma(points[:, 1:]), 0.)

        for options in [(), *law.INITIAL]:
            with self.subTest(options=options):
                reset = settings(options)[0]
                np.testing.assert_allclose(law.apply(options, reset, rows), rows, atol=1.e-12)
                grad = jax.grad(lambda t: law.apply(options, t, rows)[:, 1:].sum())
                self.assertTrue(np.isfinite(grad(reset)).all())
                self.assertEqual(float(grad(reset)[Q]) == 0., options == ("comp-off",))
                for knee in (0., 1.):
                    for slope in (0., .5, 1.):
                        theta = settings(options, (1., knee, slope))[0]
                        self.assertTrue(np.isfinite(grad(theta)).all())
                        mapped = law.apply(options, theta, rows)
                        np.testing.assert_array_equal(np.sign(mapped[:, 0]), np.sign(rows[:, 0]))
                        np.testing.assert_allclose(mapped[:, 1] * rows[:, 2], mapped[:, 2] * rows[:, 1], atol=1.e-10)
                        np.testing.assert_allclose(axis(mapped, theta[S]), axis(rows, theta[S]), atol=1.e-8, rtol=1.e-10)
                        back = law.apply(options, theta, mapped, inverse=True)
                        np.testing.assert_allclose(back, rows, atol=1.e-8, rtol=1.e-8)

    def test_scalar_curves(self):
        x = np.array([0., 1.e-7, .01, .04, .1, 10., 200., 800.])
        points = jnp.column_stack((jnp.zeros_like(x), x, jnp.zeros_like(x)))
        q = 2.
        k = q / 100.
        laws = {
            "comp-algebraic": x / np.sqrt(1. + (k * x)**2),
            "comp-scaled": x / (1. + 2. * k * x),
            "comp-soft": x / (1. + np.sqrt(k * x))**2,
            "comp-round": x / (1. + (k * x)**1.5)**(2. / 3.),
            "comp-root": 2. * x / (1. + np.sqrt(1. + 4. * k * x)),
            "comp-log": np.log1p(k * x) / k,
            "comp-asinh": np.arcsinh(k * x) / k,
            "comp-retain": .1 * x + .9 * x / (1. + k * x),
        }
        for key, expected in laws.items():
            with self.subTest(key=key):
                options = (key,)
                theta = settings(options, (q / 8., 0., .5))[0]
                actual = law.apply(options, theta, points)
                np.testing.assert_allclose(actual[:, 1], expected, atol=1.e-15, rtol=1.e-12)
                self.assertTrue(np.all(np.diff(actual[:, 1]) > 0.))
                self.assertEqual(bool(np.isfinite(law.apply(options, theta, points, inverse=True)).all()),
                                 key in ("comp-root", "comp-log", "comp-asinh", "comp-retain"))
