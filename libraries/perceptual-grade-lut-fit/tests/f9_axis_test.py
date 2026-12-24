"""Check F9 slope-axis joins, arithmetic inverses and signed Compression."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_compression as prior, alt_order_knots, f9_axis as laws, f9_model as model, stages, warp_cost,
)


def _points(A, position):
    near = np.array([1. - 1.e-8, 1., 1. + 1.e-8])
    h = A * np.r_[0., 1.e-10, .2, .5 * near, .75, near, 2., 10.]
    heights = np.r_[-h[:0:-1], h]
    knee = stages.chroma_slope.raw_saturation(position)
    c = np.column_stack((np.abs(heights[:, None]) * knee * near,
                         np.broadcast_to([0., 1.e-5, 1., 20., 120., 400.], (len(heights), 6)))).ravel()
    return jnp.asarray(np.column_stack((np.repeat(heights, 9), .6 * c, -.8 * c)))


def _settings(strength, position, slope):
    return jnp.asarray(model.BASELINE.reset).at[prior.Q:prior.S + 1].set(
        jnp.array([strength, position, slope]))


class F9AxisTest(unittest.TestCase):
    def test_slope_and_inverse(self):
        A = 70.
        j = jnp.asarray(np.unique(np.r_[np.geomspace(1.e-10, 1.e6, 1024),
                                        .5 * A + np.array([-1.e-7, 0., 1.e-7]),
                                        A + np.array([-1.e-7, 0., 1.e-7])]))
        for kind in laws.KINDS:
            with self.subTest(kind=kind):
                y, dy = jax.jvp(lambda v: laws.axis(kind, v, A), (j,), (jnp.ones_like(j),))
                self.assertTrue(np.all(np.diff(y) > 0.) and np.all(dy >= 1. - 1.e-12))
                if kind in laws.BRIDGES:
                    d, k = laws.BRIDGES[kind], A / 2.
                    expected = np.where(j < k, d * (k / j)**2, np.interp(j, [k, A], [d, 1.]))
                    np.testing.assert_allclose(dy, expected, rtol=1.e-13)
                    self.assertAlmostEqual(float(laws.axis(kind, k, A)), (3. - d) * k / 2.)
                if kind in laws.SMOOTH:
                    np.testing.assert_allclose(dy, 1. + (A / j)**(1. + laws.SMOOTH[kind]), rtol=1.e-13)
                else:
                    np.testing.assert_array_equal(y[j >= A], j[j >= A])
                np.testing.assert_allclose(laws.root(kind, y, A), j, rtol=1.e-12)
                for rate in (-.9, 0., .9):
                    p = y - rate * j
                    recovered, slope = jax.jvp(lambda x: laws.root(kind, x, A, rate),
                                               (p,), (jnp.ones_like(p),))
                    np.testing.assert_allclose(recovered, j, rtol=1.e-12)
                    np.testing.assert_allclose(slope * (dy - rate), 1., rtol=1.e-12)

    def test_discriminant_crossing(self):
        # b = −3 and c = 4 give a repeated root −2 and a simple positive root 1.
        b = -3. + jnp.array([-1.e-9, 0., 1.e-9])
        c = jnp.full_like(b, 4.)
        fn = jax.jit(jax.vmap(jax.value_and_grad(laws._positive_cubic, (0, 1))))
        x, (db, dc) = fn(b, c)
        np.testing.assert_allclose(x**3 - b * x**2, c, rtol=1.e-14)
        np.testing.assert_allclose(x, 1., atol=1.e-9)
        np.testing.assert_allclose(db, 1. / 9., rtol=1.e-9)
        np.testing.assert_allclose(dc, 1. / 9., rtol=1.e-9)
        for kind in ("smooth-half", "smooth-two"):
            for inverse in (True, False):
                def stage(t, rows):
                    return laws.compress(kind, t, rows, 65., inverse=inverse)

                counts = warp_cost.measure(stage, _settings(.8, .65, .75), jnp.ones((1, 3)))["counts"]
                for op in ("pow", "trig", "inverse_trig"):
                    self.assertEqual(counts[op], 2)

    def test_signed_roundtrip(self):
        for kind in laws.KINDS:
            for A, position in ((1., 0.), (65., .65), (100., .95)):
                points = _points(A, position)
                bound = stages.chroma_slope.slope_limit(position)
                inside = np.linalg.norm(points[:, 1:], axis=1) <= (
                    np.abs(points[:, 0]) * stages.chroma_slope.raw_saturation(position))
                for strength, slope in ((0., bound), (2., -bound), (2., 0.), (2., bound)):
                    with self.subTest(kind=kind, A=A, strength=strength, slope=slope):
                        theta = _settings(strength, position, slope)
                        moved = laws.compress(kind, theta, points, A)
                        back = laws.compress(kind, theta, moved, A, inverse=True)
                        np.testing.assert_allclose(back, points, rtol=1.e-8, atol=1.e-8)
                        np.testing.assert_array_equal(np.sign(moved[:, 0]), np.sign(points[:, 0]))
                        np.testing.assert_allclose(moved[inside], points[inside], rtol=1.e-12, atol=1.e-12)
                        if strength == 0.:
                            np.testing.assert_array_equal(moved, points)
                        if slope == 0.:
                            np.testing.assert_array_equal(moved[:, 0], points[:, 0])

    def test_signed_gradient(self):
        A = 65.
        points = _points(A, .65)
        theta = _settings(.8, .65, .75)
        for kind in laws.KINDS:
            with self.subTest(kind=kind):
                def f(t, x, a):
                    return laws.compress(kind, t, x, a)

                gradients = jax.grad(lambda *args: f(*args).sum(), (0, 1, 2))(theta, points, A)
                self.assertTrue(all(np.isfinite(g).all() for g in gradients))
                _, tangent = jax.jvp(lambda x: f(theta, x, A), (points,),
                                     (jnp.zeros_like(points).at[:, 0].set(1.),))
                signed = np.asarray(tangent[:, 0]).reshape(-1, 9)
                np.testing.assert_allclose(signed, signed[::-1], rtol=1.e-11)
                np.testing.assert_array_equal(tangent[points[:, 0] == 0., 0], 1.)
                step = 1.e-5
                delta = (f(theta, points, A + step) - f(theta, points, A - step)).sum() / (2. * step)
                np.testing.assert_allclose(gradients[2], delta, rtol=1.e-5, atol=1.e-5)

    def test_prior_replay(self):
        points = _points(65., .65)
        theta = _settings(.8, .65, -.8)
        knots = alt_order_knots.knots((*model.LOCATIONS[:5], 65., *model.LOCATIONS[6:]))
        for kind, power in (("gentle", .5), ("reciprocal", 1.), ("strong", 2.)):
            design = model.Design(shapes=(.5, 2., power))
            before = model.compress(design, theta, points, knots)
            np.testing.assert_allclose(laws.compress(kind, theta, points, 65.), before, atol=1.e-12)
