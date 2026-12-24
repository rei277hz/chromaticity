"""Angular interpolation, derivative continuity, wrapped inverse and fitting gradients."""
from functools import partial
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_warp, alt_warp_angle as model, alt_warp_checks, warp


def edited():
    anchors = jnp.zeros((6, 5))
    anchors = anchors.at[:, 2].set(jnp.array([164., 159., 178., -165., -169., -163.]))
    return anchors.at[:, 4].set(jnp.array([90., 0., -90., 45., -72., -10.]))


@partial(jax.jit, static_argnums=0)
def round_trip(options, anchors, h):
    i, t = warp.sector_fraction(h)
    segment = model.hue_segment(options, anchors, i, t)
    dest = h + anchors[i, 2] + segment - 60. * t
    restored_i, restored_t = model.source(options, anchors, jnp.mod(dest, 360.))
    restored = 30. + 60. * (restored_i + restored_t)
    return dest, jnp.mod(restored - h + 180., 360.) - 180.


class AngleTest(unittest.TestCase):
    def test_wrap_knots_and_reset(self):
        h = jnp.linspace(-180., 180., 7201)
        anchors = edited()
        gaps = jnp.mod(60. + jnp.roll(anchors[:, 2], -1) - anchors[:, 2], 360.)
        i = jnp.arange(6)
        for options in model.INITIAL:
            with self.subTest(options=options):
                self.assertTrue(model.compatible(options))
                for values, expected in ((0., 0.), (.5, gaps * (.5 + .005 * anchors[:, 4])), (1., gaps)):
                    actual = model.hue_segment(options, anchors, i, jnp.full_like(i, values, dtype=float))
                    np.testing.assert_allclose(actual, expected, atol=1.e-12)
                dest, error = round_trip(options, anchors, h)
                dest = np.unwrap(np.asarray(dest), period=360.)
                self.assertTrue(np.all(np.diff(dest) > 0.))
                self.assertAlmostEqual(float(dest[-1] - dest[0]), 360.)
                np.testing.assert_allclose(error, 0., atol=1.e-9)
                identity, _ = round_trip(options, jnp.zeros_like(anchors), h)
                np.testing.assert_allclose(identity, h, atol=1.e-12)

    def test_smooth_knots_and_gradients(self):
        anchors = edited()
        i = jnp.arange(6)
        for options in model.INITIAL:
            with self.subTest(options=options):
                def velocity(t):
                    samples = jnp.full((6,), t)
                    fn = lambda x: model.hue_segment(options, anchors, i, x)
                    return jax.jvp(fn, (samples,), (jnp.ones_like(samples),))[1]
                if options != ("hue-linear",):
                    np.testing.assert_allclose(velocity(.5 - 1.e-11), velocity(.5), rtol=1.e-7, atol=1.e-7)
                    np.testing.assert_allclose(velocity(0.), jnp.roll(velocity(1.), 1), atol=1.e-10)
                fn = lambda a: model.hue_segment(options, a, i, jnp.linspace(.1, .91, 6)).sum()
                grad = jax.grad(fn)(anchors)
                self.assertTrue(np.isfinite(grad).all())
                midpoint = lambda a: model.hue_segment(options, a, i, .5).sum()
                gaps = jnp.mod(60. + jnp.roll(anchors[:, 2], -1) - anchors[:, 2], 360.)
                np.testing.assert_allclose(jax.grad(midpoint)(anchors)[:, 4], .005 * gaps)
                self.assertTrue(np.isfinite(jax.grad(fn)(jnp.zeros_like(anchors))).all())

    def test_midpoint_shapes_and_extreme_sector(self):
        anchor = jnp.zeros((6, 5)).at[0, 4].set(60.)
        t = jnp.asarray([.25, .75])
        i = jnp.zeros_like(t, dtype=int)
        narrow, original, wide = [model.hue_segment(opt, anchor, i, t)
                                  for opt in (("hue-tight",), (), ("hue-wide",))]
        self.assertTrue(np.all(narrow < original) and np.all(original < wide))
        # A nearly collapsed sector and the two most extreme midpoint trims.
        anchor = anchor.at[1, 2].set(-59.99).at[:2, 4].set(jnp.array([90., -90.]))
        h = jnp.linspace(30., 390., 7201)
        for options in model.INITIAL:
            with self.subTest(options=options):
                dest, err = round_trip(options, anchor, h)
                self.assertTrue(np.all(np.diff(dest) > 0.))
                np.testing.assert_allclose(err, 0., atol=1.e-6)

    def test_existing_maps(self):
        h = jnp.linspace(0., 360., 721)
        i, t = warp.sector_fraction(h)
        a = edited()
        self.assertFalse(model.compatible(("hue-unit", "hue-linear")))
        self.assertFalse(model.compatible(("hue-minmod", "hue-geometric")))
        self.assertTrue(model.compatible(("density-linear", "hue-wide")))
        for options in ((), ("hue-cubic",), ("hue-geometric",), ("hue-arithmetic",)):
            np.testing.assert_array_equal(model.hue_segment(options, a, i, t), alt_warp.hue_segment(options, a, i, t))
            np.testing.assert_array_equal(model.source(options, a, h), alt_warp_checks._source(options, a, h))
