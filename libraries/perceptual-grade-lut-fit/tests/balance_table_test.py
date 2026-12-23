"""Reversible integrated Tone, including the independent forward and inverse paths."""
import json
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_model, balance_table as lookup, control_appearance, control_landmarks as anchors, warp_pipeline,
)


_TARGET = jnp.array([0., 9., 45., 100., 180.])
_ROWS = jnp.array([[0., 0., 0.], [0., 6., 2.], [-.001, -1., 2.], [-5., 0., 0.], [-40., 10., -9.],
                   [-140., 100., -50.], [1., 0., 0.], [27., -9., 14.], [120., 5., -41.], [5000., 18., 2.]])


def _settings():
    theta = alt_model.BASELINE.reset.copy()
    theta[9:12] = [.8, 43., 1600.]
    theta[anchors.FIT], theta[anchors.SHADOW] = .25, 1.25
    theta[control_appearance.FOLLOW] = -.83
    return jnp.asarray(theta)


class BalanceTableTest(unittest.TestCase):
    def test_reverse_directory(self):
        for fit, dtype in ((-2., np.float32), (4., np.float64)):
            # Nearly coincident source controls exercise the native spacing guard.
            theta = _settings().at[9:11].set(2.).at[anchors.FIT].set(fit)
            table = lookup.build(theta, _TARGET, 1024, dtype=dtype)
            ids = np.floor(table.values[1:-1] * table.scale).astype(np.int32)
            self.assertTrue(np.all(np.diff(ids) > 0))
            np.testing.assert_array_equal(table.directory[ids], np.arange(len(ids)))
            y = np.r_[table.values, np.nextafter(table.values[1:], dtype(0.)),
                      np.nextafter(table.values, dtype(np.inf)), 2 * table.values[-1]].astype(dtype)
            x, slope = lookup._lookup(np, table, y, True)
            recovered, _ = lookup._lookup(np, table, x, False)
            np.testing.assert_allclose(recovered, y, rtol=2.e-6 if dtype == np.float32 else 1.e-12,
                                       atol=np.finfo(dtype).tiny)
            self.assertTrue(np.all(slope > 0.))
            padded = lookup.pad(table, len(table.directory) + 32)
            np.testing.assert_array_equal(lookup._lookup(np, padded, y, True)[0], x)
            self.assertRaises(ValueError, lookup.pad, table, len(table.directory) - 1)

    def test_exact_zero_joins_signed_rays_and_tail(self):
        theta = _settings()
        table = lookup.build(theta, _TARGET, 4096)
        x = jnp.array([-1.e7, -50., -.05, 0., .05, 50., 1.e7])
        y, e = lookup.evaluate(table, x)
        back, inverse_e = lookup.evaluate(table, y, inverse=True)
        self.assertEqual(float(y[3]), 0.)
        self.assertEqual(float(e[3]), 1.)
        np.testing.assert_allclose(back, x, rtol=1.e-12)
        np.testing.assert_allclose(e, inverse_e, rtol=1.e-12)
        reference = warp_pipeline._tone(theta, _ROWS, (_TARGET,), False, False)
        for follow in (True, False):
            for paired in (True, False):
                def apply(p, rows, inverse):
                    return lookup.tone(p, rows, _TARGET, table if paired or inverse else None,
                                       forward_table=paired, inverse=inverse, follow=follow)

                mapped = apply(theta, _ROWS, False)
                if follow and not paired:
                    np.testing.assert_allclose(mapped, reference, rtol=1.e-12, atol=1.e-12)
                    grad = jax.grad(lambda p: apply(p, _ROWS, False).sum())(theta)
                    self.assertTrue(np.isfinite(grad).all())
                    self.assertNotEqual(float(grad[anchors.FIT]), 0.)
                recovered = apply(theta, mapped, True)
                np.testing.assert_allclose(recovered, _ROWS, rtol=1.e-8, atol=1.e-8)

    def test_true_derivative_and_no_iterative_solve(self):
        table = lookup.build(_settings(), _TARGET, 1024)
        x = jnp.array([.01, 4., 9., 31., 50., 70., 188., 5000.])
        (y, e), (slope, _) = jax.jvp(lambda v: lookup.evaluate(table, v), (x,), (jnp.ones_like(x),))
        np.testing.assert_allclose(e, slope * x / y, rtol=1.e-12)
        graph = jax.make_jaxpr(lambda t, v: lookup.evaluate(t, v, inverse=True))(table, y)
        for name in ("while[", "scan[", "searchsorted"):
            self.assertNotIn(name, str(graph))

    def test_audit_and_cost(self):
        theta = _settings()
        table = lookup.build(theta, _TARGET, 4096)
        result = lookup.audit(theta, _TARGET, table)
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["paired_passed"], result)
        self.assertTrue(result["inverse_passed"], result)
        self.assertLess(result["fp64"]["roundtrip"], 1.e-12)
        self.assertGreater(result["setup"]["counts"]["exp_log"], 0)
        self.assertEqual(result["setup"]["bytes64"], sum(v.nbytes for v in table))
        self.assertLess(lookup.remap_cost(table)["cpu"], lookup.remap_cost(table, inverse=True)["cpu"])
        comparison = lookup.quintic(theta, _TARGET)
        self.assertTrue(comparison["passed"], comparison)
        self.assertGreater(comparison["cost"]["gpu"], 0)
        self.assertEqual(comparison["bytes"], 512 * 16)
        self.assertRaises(ValueError, lookup.build, theta, _TARGET, 300)


if __name__ == "__main__":
    unittest.main()
