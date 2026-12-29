"""B17 analytic shoulders and their coupling to B16's two Density paths."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import b16_capacity, b16_spec
from color_tools.perceptual_grade_lut_fit import b17_capacity as cap, b17_model as model


ANCHOR = b16_spec.LOCATIONS[5]


def polar(hue, height, u, gamut):
    hue, height, u = np.broadcast_arrays(hue, height, u)
    angle = np.deg2rad(hue)
    radius = u * b16_capacity.capacity(hue, height, gamut)
    return np.stack([height, radius * np.cos(angle), radius * np.sin(angle)], axis=-1)


def direct(x, r, z, family):
    """Independent expression on a range where the direct powers fit."""
    p = -np.log(2.) / np.log(r)
    if family == "C":
        return x / (1. + 2. * x**(p * (1. + .5 * z)) + x**(2. * p))**(.5 / p)
    if family == "D":
        x = x + (.75 * z - .15 * z**2) * np.maximum(0., x - 1.)**3 / np.maximum(x, 1.)**2
    return x / (1. + x**p)**(1. / p)


class ShoulderTests(unittest.TestCase):
    def test_layouts_and_fitted_ranges(self):
        for family in cap.MODELS:
            for path in cap.PATHS:
                d = model.design(family, path)
                extended = family in ("C", "D")
                self.assertEqual(d.mask("xyz").sum(), 60)
                active = d.mask("aces")
                self.assertEqual(active.sum(), 63 + extended)
                self.assertEqual(active[model.OUTPUT].tolist(), [True, True, extended, False, True])
                np.testing.assert_allclose(model.decode(d.origin, active, d), d.reset, atol=1.e-10)
                for stop in (0., 1.):
                    z = d.origin.copy()
                    z[model.OUTPUT] = stop
                    out = np.asarray(model.decode(z, active, d))
                    np.testing.assert_allclose(out[model.OUTPUT], [
                        .125 + .865 * stop, .99999 * stop, (2. * stop - 1.) if extended else 0., 1.,
                        2. * stop - 1.])
                    np.testing.assert_allclose(model.decode(z, d.mask("xyz"), d), d.reset, atol=1.e-10)
        for family, path in (("E", "original"), ("A", "baseline")):
            with self.assertRaises(ValueError):
                model.design(family, path)

    def test_b_exact_reparameterization(self):
        k, r = np.meshgrid([0., .0001, .4, .65, .97, .9999, .99999], [.125, .126, .25, .6, .98, .99])
        knobs = cap.to_b(k, r)
        decoded = cap.from_b(*knobs)
        np.testing.assert_allclose(decoded, [k, r], rtol=0., atol=1.e-10)
        np.testing.assert_allclose(cap.from_b(.65, .25), [.65, .25], atol=1.e-15)
        k, r = cap.from_b(k, r)
        usage = k + (1. - k) * r
        np.testing.assert_allclose(usage, np.broadcast_to(usage[:, :1], usage.shape), atol=1.e-15)
        self.assertGreaterEqual(np.diff(k, axis=1).min(), -1.e-15)
        self.assertGreater(np.diff(usage, axis=0).min(), 0.)
        self.assertGreaterEqual(r.min(), .125 - 1.e-14)
        self.assertLessEqual(r.max(), .99 + 1.e-14)

    def test_reciprocal_form_and_asymptote(self):
        x = np.r_[0., np.geomspace(1.e-12, 1., 100), np.geomspace(1., 100., 100)]
        r = np.array([.125, .25, .48, .8, .99])[:, None, None]
        z = np.linspace(-1., 1., 11)[:, None]
        for family in cap.MODELS:
            y = cap.shoulder(x, 1., r, z, family)
            np.testing.assert_allclose(y, direct(x, r, z, family), atol=1.e-14, rtol=1.e-13)
            far = cap.shoulder(np.array([1.e50, 1.e150, 1.e300]), 1., r, z, family)
            # The slowest C tail falls off with exponent 1/6.
            self.assertTrue(np.all(np.isfinite(far) & (far <= 1.)))
            np.testing.assert_allclose(far[..., -1], 1., atol=1.e-15)
            np.testing.assert_array_equal(cap.shoulder(x, 0., r, z, family), 0.)

    def test_monotone_concave_and_smooth_at_joins(self):
        r = jnp.array([.125, .25, .4, .7, .95, .99])[:, None, None]
        z = jnp.linspace(-1., 1., 17)[:, None]
        x = jnp.array(np.unique(np.r_[np.geomspace(1.e-5, 1.e4, 401), np.linspace(.75, 1.25, 101)]))
        for family in ("A", "C", "D"):
            def curve(x):
                return cap.shoulder(x, 1., r, z, family)

            def slope(x):
                return jax.jvp(curve, (x,), (jnp.ones_like(x),))[1]

            rate, curvature = jax.jvp(slope, (x,), (jnp.ones_like(x),))
            self.assertGreaterEqual(float(rate.min()), -1.e-13)
            self.assertLessEqual(float(rate.max()), 1. + 1.e-13)
            self.assertLessEqual(float(curvature.max()), 1.e-11)
            np.testing.assert_allclose(slope(jnp.array(0.)), 1., atol=1.e-14)
            np.testing.assert_allclose(np.asarray(curve(1.)) / r, 1., atol=1.e-14)
            seam = jnp.array([1. - 1.e-9, 1., 1. + 1.e-9])
            rate, curvature = jax.jvp(slope, (seam,), (jnp.ones_like(seam),))
            self.assertLess(np.abs(np.diff(rate)).max(), 1.e-7)
            self.assertLess(np.abs(np.diff(curvature)).max(), 1.e-6)

    def test_shape_and_tail_directions(self):
        x, z = np.array([.25, .75, 1., 2., 4., 100.]), np.linspace(-1., 1., 41)[:, None]
        c = np.diff(cap.shoulder(x, 1., .25, z, "C"), axis=0)
        self.assertTrue(np.all(c[:, :2] > 0.))
        np.testing.assert_array_equal(c[:, 2], 0.)
        self.assertTrue(np.all(c[:, 3:] < 0.))
        d = np.diff(cap.shoulder(x, 1., .25, z, "D"), axis=0)
        np.testing.assert_array_equal(d[:, :3], 0.)
        self.assertTrue(np.all(d[:, 3:] > 0.))

    def test_paths_restore_relative_chroma_and_preserve_hue(self):
        h = np.arange(0., 360., 23.)[:, None, None]
        j = np.array([-20., -1.e-4, .001, 25., 150., 1200., 1.e5])[:, None]
        u = np.array([.01, .3, .71, 1., 1.5, 10., 100.])
        for gamut in b16_capacity.GAMUTS:
            points = polar(h, j, u, gamut)
            for path in cap.PATHS:
                b16 = b16_capacity.compress(points, 1., .65, .72, ANCHOR, path, gamut)
                for family in cap.MODELS:
                    reset = cap.compress(points, .65, .25, 0., .72, ANCHOR, family, path, gamut)
                    np.testing.assert_allclose(reset, b16, rtol=1.e-11, atol=1.e-11)
                    for density in (-1., 0., 1.):
                        k, r = cap.from_b(.4, .5) if family == "B" else (.4, .5)
                        q = cap.compress(points, .4, .5, .9, density, ANCHOR, family, path, gamut)
                        v = np.where(u <= k, u, k + (1. - k) * direct(
                            np.maximum(0., u - k) / (1. - k), r, .9, family))
                        np.testing.assert_array_equal(q[..., u < k, :], points[..., u < k, :])
                        np.testing.assert_array_equal(np.sign(q[..., 0]), np.sign(points[..., 0]))
                        np.testing.assert_allclose(q, polar(h, q[..., 0], v, gamut), rtol=1.e-10, atol=1.e-11)
                        if density == 0.:
                            np.testing.assert_array_equal(q[..., 0], points[..., 0])

    def test_black_and_gradients_including_reset(self):
        points = jnp.array([[0., 0., 0.], [0., 12., -4.], [100., 0., 0.], [75., 100., 30.],
                            [-50., -20., 55.], [1.e-6, 20., -10.]])
        for path in cap.PATHS:
            for family in cap.MODELS:
                def bend(p, sliders):
                    return cap.compress(p, *sliders, ANCHOR, family, path)

                result = bend(points, [.65, .25, 0., 0.])
                np.testing.assert_array_equal(result[:3], [[0., 0., 0.], [0., 0., 0.], [100., 0., 0.]])
                gradient = jax.jit(jax.grad(lambda p, s: bend(p, s).sum(), argnums=(0, 1)))
                for controls in ([0., .125, -1., -1.], [.99999, .99, 1., 1.], [.65, .25, 0., 0.]):
                    dp, ds = gradient(points, jnp.array(controls))
                    self.assertTrue(np.isfinite(dp).all() and np.isfinite(ds).all())
                self.assertGreater(abs(ds[3]), 1.e-6)
                if family in ("C", "D"):
                    self.assertGreater(abs(ds[2]), 1.e-6)
