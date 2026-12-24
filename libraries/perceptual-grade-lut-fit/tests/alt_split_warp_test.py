"""Independent Warp components use the hue and saturation at their actual position."""
from functools import partial
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_split_warp as split, alt_warp, alt_warp_checks, control_hue, control_toning, full,
)


def settings():
    theta = control_hue.BASELINE.reset.copy()
    anchors = theta[full.WARP][:-1].reshape(6, 5)
    anchors[:, 0] = [-.5, .25, .1, -.38, .5, 0.]
    anchors[:, 1] = [-95., 150., 0., 30., -75., 100.]
    anchors[:, 2] = [164., 159., 178., -165., -169., -163.]
    anchors[:, 3] = [-1., -.2, 1., .2, -.7, .1]
    anchors[:, 4] = [90., 0., -90., 45., -72., -10.]
    return jnp.asarray(theta)


class SplitWarpTest(unittest.TestCase):
    def test_recovery_and_reference(self):
        rows = jnp.asarray(alt_warp_checks._probes())
        theta = settings()
        no_ev = theta.at[alt_warp._EXPOSURES].set(0.)
        expected = alt_warp.apply((), no_ev, rows)
        np.testing.assert_array_equal(split.apply("X", theta, rows), expected)
        density = split.apply("D", theta, rows)
        np.testing.assert_allclose(split.apply("H", theta, density), expected, atol=2.e-10)
        for token in "HDEX":
            with self.subTest(token=token):
                result = split.screen(token, theta, rows)
                self.assertTrue(result["passed"], result)
                self.assertEqual(result["failures"], 0)
                self.assertIn("max_ray_error" if token == "E" else "max_brightness_error", result)
                self.assertTrue(split.curves(token, theta))
                np.testing.assert_allclose(split.apply(token, control_hue.BASELINE.reset, rows), rows, atol=1.e-11)
        with self.assertRaises(ValueError):
            split.apply("?", theta, rows)

    def test_current_hue_and_protection(self):
        theta = settings().at[full.WARP.start + 2:full.WARP.stop - 1:5].set(120.)
        # At the same saturation Red has -0.5 EV and Green +0.1 EV.
        # Raising Red by 120 degrees makes subsequent lookups read Green.
        half = float(theta[full.WARP.stop - 1])
        row = jnp.asarray([[100., 100. * half * np.cos(np.pi / 6.), 50. * half]])
        shifted = split.apply("H", theta, row)
        np.testing.assert_allclose(split.apply("E", theta, row), row * np.exp2(-.25), atol=1.e-11)
        np.testing.assert_allclose(split.apply("E", theta, shifted), shifted * np.exp2(.05), atol=1.e-11)
        np.testing.assert_allclose(split.apply("D", theta, shifted), shifted, atol=1.e-11)
        edited = split.apply("D", theta, row)
        np.testing.assert_allclose(control_toning.brightness(edited), control_toning.brightness(row))
        np.testing.assert_allclose(split.apply("E", theta, edited), edited * np.exp2(-.5 * .05**2 / (1. + .05**2)),
                                   atol=1.e-11)
        self.assertFalse(np.allclose(split.apply("X", theta, row), shifted))

    def test_static_branches_and_gradients(self):
        theta = settings()
        rows = jnp.asarray(np.random.default_rng(12).normal(size=(28, 3)))
        branches = [partial(split.apply, key) for key in "HDEX"]
        ids = jnp.arange(len(rows)) % 4
        def run(t):
            return jax.vmap(lambda i, row: jax.lax.switch(i, branches, t, row))(ids, rows)
        actual = jax.jit(run)(theta)
        for i, token in enumerate("HDEX"):
            np.testing.assert_allclose(actual[i::4], split.apply(token, theta, rows[i::4]), atol=1.e-11)
        grad = jax.jit(jax.grad(lambda t: run(t).sum()))(theta)
        self.assertTrue(np.isfinite(grad).all())
        np.testing.assert_array_equal(grad[:full.WARP.start], 0.)
        np.testing.assert_array_equal(grad[full.WARP.stop:], 0.)
        self.assertNotEqual(float(grad[full.WARP.stop - 1]), 0.)
