import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_interleave, alt_model, alt_order_knots
from color_tools.perceptual_grade_lut_fit import control_toning_search as search, full, warp_cost
from color_tools.perceptual_grade_lut_fit import warp_model as model, warp_kernels as kernels


class WarpModelTest(unittest.TestCase):
    def test_parent_parity(self):
        rgb = np.array([[.5, -.1, .1], [.3, .2, .1], [2., 1., .6]])
        for family in model.FAMILIES[:3]:
            d = model.Design(family)
            for mode in ("xyz", "aces"):
                z = search.tasks([d], mode)[2][2]
                theta = model.decode(z, d.mask(mode), d)
                self.assertEqual(int(d.mask(mode).sum()), 62 if mode == "xyz" else 66 if d.f9 else 69)
                if d.f9:
                    old = alt_model.Design.make(
                        {**dict(d.controls.edits), "toning": model.pipeline._TINT,
                         "black": ("black-endpoint-shared", "black-fraction-shared", "black-negative-cubic")},
                        {"black-endpoint-shared": d.locations[6], "black-fraction-shared": d.locations[9]}, d.order)
                    expected = alt_model.predict(alt_order_knots.settings(theta, alt_order_knots.knots(d.locations)),
                                                 rgb, mode=mode, design=old)
                else:
                    expected = alt_interleave.predict(theta, rgb, mode=mode, design=d.layout)
                actual = model.predict(theta, rgb, mode=mode, design=d)
                np.testing.assert_allclose(actual, expected, rtol=1.e-9, atol=1.e-9)
                np.testing.assert_allclose(model.decode(d.origin, d.mask(mode), d)[d.mask(mode)],
                                           d.reset[d.mask(mode)], atol=1.e-10)

    def test_matrix(self):
        self.assertEqual(len(kernels.CHOICES) * len(model.FAMILIES), 960)
        self.assertEqual(len(set(kernels.CHOICES)), 192)
        for family in model.CONTROLS:
            d = model.Design(family)
            self.assertEqual(d, model.Design.read(d.fields()))
            for options in ({}, {"display": True}, {"inverse": True}):
                trace = warp_cost.measure(lambda theta, rgb: model.grade(theta, rgb, design=d, **options),
                                          jnp.asarray(d.reset), jnp.ones((1, 3)))
                self.assertGreater(trace["cpu"], 0)
                self.assertIn("E", trace["stages"])
                self.assertIn("T", trace["stages"])

    def test_interpolation(self):
        d = model.Design("split")
        theta = model.decode(search.tasks([d], "xyz", starts=8)[5][2], d.mask("xyz"), d)
        a = theta[full.WARP][:-1].reshape(6, 5)
        g = 1. + .01 * a[:, 1]
        i = jnp.arange(6)
        for law in kernels.DENSITY:
            gain = lambda t: kernels.density(law, a, i, jnp.full(6, t))
            np.testing.assert_allclose(gain(0.), g)
            np.testing.assert_allclose(gain(1.), np.roll(g, -1))
            if law[1] == "knots":
                np.testing.assert_allclose(gain(.5), np.sqrt(g * np.roll(g, -1)) * 2.**a[:, 3])
            self.assertTrue(jnp.isfinite(jax.grad(lambda t: gain(t).sum())(.4)))
        for law in kernels.EXPOSURE:
            np.testing.assert_allclose(kernels.exposure(law, a[:, 0], i, jnp.ones(6)), np.roll(a[:, 0], -1),
                                       atol=1.e-12)
