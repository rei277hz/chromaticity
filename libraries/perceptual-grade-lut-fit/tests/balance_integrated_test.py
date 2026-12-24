"""Match the original forward curve and its training coordinates before preparing tables."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_order_knots, alt_tone, balance_integrated as model, balance_model as exact,
    control_toning_search as search, warp_model,
)


class IntegratedTest(unittest.TestCase):
    def test_orders_and_reductions(self):
        for d, e in zip(model.ORDERS, exact.ORDERS, strict=True):
            self.assertEqual(d.order, e.order)
            self.assertEqual(d.hue, e.hue)
            self.assertEqual(d.key, "integrated-" + e.key)
            self.assertEqual(model.Design.read(d.fields()), d)
            self.assertEqual(d.fields()["controls"], e.fields()["controls"])
        for edits in exact.REDUCTIONS:
            d = model.Design(edits=edits)
            self.assertEqual(d.fields()["controls"], exact.Design(edits=edits).fields()["controls"])
        self.assertFalse(model.Design(edits=("drop-tangent",)).mask("aces")[alt_tone.FIT])

    def test_forward_and_gradients(self):
        d = model.Design()
        prior = warp_model.Design("together", 44, d.locations)
        rows = jnp.array([[-.1, 0., 1.], [1., 1., 1.], [2., .1, .6]])
        active = d.mask("aces")
        start = search.tasks([d], "aces", starts=8)[4][2]
        theta = model.decode(start, active, d)
        self.assertAlmostEqual(float(theta[alt_tone.FIT]), 6. * start[alt_tone.FIT] - 2.)
        knots = alt_order_knots.knots(d.locations)
        np.testing.assert_allclose(model.advance("T", theta, rows, knots, d),
                                   warp_model.advance("T", theta, rows, knots, prior, d.choice), atol=1e-12)
        grad = jax.grad(lambda u: model.predict(model.decode(u, active, d), rows, mode="aces", design=d)[1].sum())
        self.assertTrue(np.all(np.isfinite(grad(start))))
        self.assertRaises(ValueError, model.grade, theta, rows, design=d, inverse=True)
