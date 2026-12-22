"""Independent placement, inverse replay and exact equivalence in original order."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_appearance as combined, alt_split_appearance as split, control_appearance as original,
)


def settings(side=.8, slope=.7):
    design = combined._BASE
    unit = design.origin.copy()
    unit[list(original.APPEARANCE_INDICES)] = [side, 1. - side, .85, side, slope]
    return original.decode(unit, design.mask("xyz"), design)


def chart():
    j, c = np.meshgrid([-230., -65., -.001, 0., .001, 10., 65., 100., 300.], [0., .01, 2., 30., 150., 500.])
    return jnp.asarray(np.stack((j, -.6 * c, .8 * c), axis=-1).reshape(-1, 3))


class SplitAppearanceTest(unittest.TestCase):
    def test_baseline_arithmetic(self):
        points = chart()
        for theta in (jnp.asarray(combined._BASE.reset), settings(), settings(0., 0.), settings(1., 1.)):
            radial = split.apply("S", theta, points)
            moved = split.apply("C", theta, radial)
            expected = combined.apply((), theta, points)
            np.testing.assert_array_equal(moved, expected)
            undo = split.apply("C", theta, moved, inverse=True)
            restored = split.apply("S", theta, undo, inverse=True)
            np.testing.assert_array_equal(restored, combined.apply((), theta, moved, inverse=True))
            np.testing.assert_allclose(restored, points, atol=1.e-8, rtol=1.e-8)
        with self.assertRaises(ValueError):
            split.apply("SC", settings(), points)

    def test_movable_branches_and_gradients(self):
        theta, points = settings(), chart()

        def one(index, t, row):
            return jax.lax.switch(index, (lambda x: split.apply("S", t, x),
                                          lambda x: split.apply("C", t, x)), row)

        dispatch = jax.jit(jax.vmap(one, in_axes=(0, None, 0)))
        order = jnp.arange(len(points)) % 2
        s, c = (split.apply(token, theta, points) for token in "SC")
        expected = jnp.where(order[:, None] == 0, s, c)
        np.testing.assert_allclose(dispatch(order, theta, points), expected, atol=1.e-12)
        grad = jax.grad(lambda t: dispatch(order, t, points).sum())(theta)
        self.assertTrue(np.isfinite(grad).all())
        self.assertFalse(np.allclose(split.apply("S", theta, c), split.apply("C", theta, s)))
        np.testing.assert_array_equal(s[:, 0], points[:, 0])
        for token, untouched in (("S", (combined.Q, combined.K, combined.S)), ("C", (combined.A, combined.P))):
            grad = jax.grad(lambda t: split.apply(token, t, points).sum())(theta)
            np.testing.assert_array_equal(grad[np.asarray(untouched)], 0.)

    def test_screens_follow_actual_input(self):
        theta, points = settings(), chart()
        for order in ("SC", "CS"):
            rows = points
            for token in order:
                with self.subTest(order=order, token=token):
                    weights = np.arange(len(rows)) % 4
                    record = split.screen(token, theta, rows, weights=weights)
                    self.assertTrue(record["passed"], record)
                    self.assertEqual(record["chart"], len(rows))
                    self.assertGreater(record["synthetic"], 0)
                    self.assertEqual(len(record["overlap"]), 2 if token == "S" else 3)
                    curves = split.curves(token, theta)
                    radius, values = curves["Final chroma"]
                    samples = jnp.column_stack((jnp.full(len(radius), 100.), jnp.array(radius), jnp.zeros(len(radius))))
                    np.testing.assert_allclose(values, split.apply(token, theta, samples)[:, 1])
                    self.assertEqual(len(curves["Lightness shift"][1]), len(radius))
                    rows = split.apply(token, theta, rows)
        invalid = points.at[0, 1].set(jnp.nan)
        self.assertFalse(split.screen("S", theta, invalid)["passed"])
