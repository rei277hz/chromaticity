"""Signed rational shoulder variants and the common reference law."""
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import control_slope as study, stages


def apply(points, controls, a, b, inverse=False):
    return stages._shoulder(points[:, 0], points[:, 1:], controls, shadow=a, shape=b, inverse=inverse)


class SlopeTest(unittest.TestCase):
    def test_axis_and_roots(self):
        for a in (1., 65., 100.):
            levels = jnp.asarray(np.geomspace(1.e-6, 1.e4, 300))
            for b, half in zip(study.SHAPES.values(), (.4, .25, 1. / 7.), strict=True):
                axis = lambda j: stages._slope_axis(j, a, b)
                self.assertAlmostEqual(1. / float(jax.grad(axis)(a / 2.)), half)
                self.assertAlmostEqual(float(axis(a)), a)
                for delta in (-1.e-9, 0., 1.e-9):
                    self.assertAlmostEqual(float(jax.grad(axis)(a * (1. + delta))), 1.)
                for rate in (-.9, 0., .9):
                    p = axis(levels) - rate * levels
                    self.assertTrue(np.all(np.diff(p) > 0.))
                    recovered = stages._slope_root(p, a, b, rate)
                    np.testing.assert_allclose(recovered, levels, rtol=1.e-12)
                    np.testing.assert_allclose(stages._slope_root((1. - rate) * a, a, b, rate), a)
                np.testing.assert_allclose(stages._slope_root(axis(levels), a, b), levels, rtol=1.e-12)

    def test_reciprocal_equivalence(self):
        points = np.random.default_rng(510).normal(size=(2048, 3)) * [100., 120., 35.]
        points[:3] = [[0., 0., 0.], [0., 130., 0.], [-60., -22., 1.]]
        for slope in (-1., 0., 1.):
            controls = (2., .65, slope)
            settings = SimpleNamespace(**dict(zip(stages.SHOULDER_NAMES, controls, strict=True)))
            chroma = np.linalg.norm(points[:, 1:], axis=1)
            ja, c = stages.chroma_slope.map_chroma(points[:, 0], chroma, settings)
            mapped = apply(points, controls, stages.chroma_slope.SHADOW_J, 1.)
            np.testing.assert_allclose(mapped[:, 0], ja, rtol=1.e-12)
            np.testing.assert_allclose(np.linalg.norm(mapped[:, 1:], axis=1), c, rtol=1.e-12)

    def test_signed_round_trip_and_invariant(self):
        j, c = np.meshgrid([-250., -65., -20., -.001, 0., .001, 20., 65., 250.], [0., .05, 5., 90., 400.])
        points = np.stack((j, .6 * c, -.8 * c), axis=-1).reshape(-1, 3)
        for b in study.SHAPES.values():
            for knee in (0., .65, .95):
                bound = stages.chroma_slope.slope_limit(knee)
                for s in (-bound, 0., bound):
                    params = (4., knee, s)
                    mapped = np.asarray(apply(points, params, 65., b))
                    np.testing.assert_array_equal(np.sign(mapped[:, 0]), np.sign(points[:, 0]))
                    if s == 0.:
                        np.testing.assert_array_equal(mapped[:, 0], points[:, 0])
                    np.testing.assert_array_equal(apply(points, (0., knee, s), 65., b), points)
                    inactive = c.ravel() <= stages.chroma_slope.raw_saturation(knee) * np.abs(j.ravel())
                    np.testing.assert_array_equal(mapped[inactive], points[inactive])
                    np.testing.assert_allclose(apply(mapped, params, 65., b, True), points, rtol=2.e-10, atol=2.e-10)
                    def invariant(rows):
                        rows = rows[rows[:, 0] != 0.]
                        return (stages._slope_axis(np.abs(rows[:, 0]), 65., b)
                                - s * np.linalg.norm(rows[:, 1:], axis=1))
                    np.testing.assert_allclose(invariant(mapped), invariant(points), rtol=1.e-11, atol=1.e-11)
            unreachable = np.array([[1., 25., 0.], [-1., 26., 0.]])
            self.assertFalse(np.isfinite(apply(unreachable, (4., 0., .5), 65., b, True)).any())

    def test_gradients_including_unused_branches(self):
        k = stages.chroma_slope.raw_saturation(.65)
        points = jnp.array([[0., 0., 0.], [0., 20., 0.], [65., 65. * k, 0.], [-25., 31., 2.],
                            [101., -130., 6.], [380., 390., 100.]])
        for b in study.SHAPES.values():
            def score(p, a, controls):
                return apply(p, controls, a, b).sum()
            for params in ((0., .65, -.3), (1., .65, 0.), (2., .65, .4)):
                grad = jax.grad(score, (0, 1, 2))(points, 65., jnp.array(params))
                for part in grad:
                    self.assertTrue(np.isfinite(part).all())
                if params[0] == 0.:
                    self.assertNotEqual(grad[2][0], 0.)
                if params[2] == 0.:
                    self.assertNotEqual(grad[2][2], 0.)
                delta = (score(points, 65.0001, params) - score(points, 64.9999, params)) / .0002
                self.assertAlmostEqual(float(grad[1]), float(delta), places=6)
