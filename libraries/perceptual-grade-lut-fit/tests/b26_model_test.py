"""Open T17 geometry and signed-ray tests."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import b25_model, b26_model as model


class ModelTest(unittest.TestCase):
    def test_warp_coordinates_transport_and_certification(self):
        base = b25_model.design()
        mask = base.mask("xyz")
        old = base.origin.copy()
        old[model.PROTECT] = .124
        old[model.EV] = np.linspace(.3, .7, len(model.EV))
        expected = model.decode(old, mask, base)
        for law in ("linear", "precision", "exposure", "precision-exposure"):
            d = model.design_from(base, law)
            z = d.transport_pilot(old)
            theta = model.decode(z, d.mask("xyz"), d)
            np.testing.assert_allclose(theta[mask], expected[mask], rtol=1.e-12, atol=1.e-12)
            values = d.warp_values(z)
            np.testing.assert_allclose(values, base.warp_values(old), rtol=1.e-12)
            self.assertTrue(d.certified(values))
            self.assertAlmostEqual(values[-1], theta[model.PROTECT])
            low, high = [d.protect(x) for x in (0., 1.)]
            self.assertAlmostEqual(low, .008)
            self.assertAlmostEqual(high, 1.5)

    def test_control_budget_and_defaults(self):
        base = b25_model.design()
        for name in model.VARIANTS:
            d = model.design_from(base, name)
            self.assertEqual(d, model.Design.read(d.fields()))
            self.assertLessEqual(d.mask("xyz").sum(), 63)
            self.assertEqual(np.flatnonzero(d.mask("xyz") ^ d.mask("aces")).tolist(), sorted(b25_model.OUTPUT))
            for mode in ("xyz", "aces"):
                np.testing.assert_allclose(model.decode(d.origin, d.mask(mode), d), d.reset, atol=1.e-10)
            k = model.alt_order_knots.knots(d.locations)
            _, _, secants, tangents = model.prepare(d.reset, k[0], d)
            np.testing.assert_allclose(secants, 1., atol=1.e-10)
            np.testing.assert_allclose(tangents, 1., atol=1.e-10)

    def test_original_and_neutral_tapers_preserve_b25(self):
        base = b25_model.design()
        z = base.origin.copy()
        z[0] += .02
        z[9:12] += [.015, -.045, .012]
        z[list(base.regional_indices)] = [.42, .65]
        z[model.app.PIVOT] += .11
        scene = jnp.array([[.1, .2, .3], [0., 0., 0.], [-.3, .5, 1.], [1., -2., 4.]])
        theta = b25_model.decode(z, base.mask("xyz"), base)
        expected = b25_model.grade(theta, scene, design=base)
        for name in ("original", "relative-knee", "root"):
            d = model.design_from(base, name)
            unit = np.where(base.mask("xyz"), z, d.origin)
            active = model.decode(unit, d.mask("xyz"), d)
            actual = model.grade(active, scene, design=d)
            np.testing.assert_allclose(actual, expected, rtol=1.e-11, atol=1.e-12)

    def test_monotone_unbounded_shoulder_and_inverse(self):
        x = jnp.r_[0., jnp.logspace(-12., 16., 161)]
        for root in (False, True):
            for amount in (-1.6, -.2, 0., .2, 1.6):
                y = x * model.taper_gain(x, amount, 100., root=root)
                self.assertTrue(np.all(np.diff(y) > 0.))
                self.assertGreater(y[-1], 1.e8)
                recovered = y * model.taper_gain(y, amount, 100., root=root, inverse=True)
                np.testing.assert_allclose(recovered, x, rtol=1.e-10)
                gradient = jax.grad(lambda a: model.taper_gain(x, a, 100., root=root).sum())(amount)
                self.assertTrue(np.isfinite(gradient))
                self.assertLess(gradient, 0.)

    def test_zero_and_signed_lightness(self):
        x = jnp.array([[0., 0., 0.], [0., 1., 2.], [-40., 4., 5.], [40., 4., 5.], [5., 1.e5, 3.]])
        for law in ("root", "knee", "relative"):
            d = model.design_from(b25_model.design(), law)
            for s in (-.8, .8):
                t = d.reset.copy()
                t[model.TAPER] = s
                y = model.apply_taper(t, x, d)
                np.testing.assert_array_equal(y[:, 0], x[:, 0])
                np.testing.assert_array_equal(y[2, 1:], y[3, 1:])
                np.testing.assert_allclose(model.apply_taper(t, y, d, inverse=True), x, rtol=1.e-10)
