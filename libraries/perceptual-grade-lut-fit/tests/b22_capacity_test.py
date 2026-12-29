"""B22 density ray and differentiable half-power shoulder checks."""
import json
import os
from pathlib import Path
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import b16_capacity, b22_capacity, b22_spec, chart, linear


LOW, HIGH = b22_spec.DENSITY_MIN, b22_spec.DENSITY_MAX


class DensityRayTests(unittest.TestCase):
    def test_measured_limits_and_grid(self):
        report = json.loads(Path(os.environ["B22_AUDIT"]).read_text())
        self.assertEqual(report["monotone_bounds"], [LOW, HIGH])
        self.assertLessEqual(LOW, -.35)
        self.assertGreaterEqual(HIGH, .35)
        for bounds in report["elasticity"].values():
            for estimate in bounds:
                for d in (LOW, HIGH):
                    self.assertGreater(1. + d * np.log(2.) * estimate["elasticity"], 0.)
        smallest = next(row["steps"] for row in report["candidates"]
                        if all(case["relative"] < .01 for case in row["errors"]))
        self.assertEqual(b22_spec.RAY_STEPS, smallest)
        self.assertEqual(set(report["vs_bisection"]), set(b16_capacity.GAMUTS))
        for cases in report["probes"].values():
            for case in cases:
                self.assertGreater(case["min_slope"], 0.)
                self.assertEqual(case["folds"], 0)
                self.assertEqual(case["extra_crossings"], 0)
        for stats in report["vs_bisection"].values():
            self.assertLess(stats["max_relative"], .01)
            self.assertEqual(stats["direction_errors"], 0)
            self.assertEqual(stats["sign_errors"], 0)

    def test_identity_knee_and_zero_capacity(self):
        samples = np.array([[0., 0., 0.], [0., 12., -4.], [1.e-9, 0., 0.],
                            [100., 0., 0.], [-100., 120., 10.], [1.e5, 4., 20.]])
        for gamut in b16_capacity.GAMUTS:
            compress = jax.jit(lambda *args: b22_capacity.compress(*args, gamut=gamut))
            for d in (LOW, 0., HIGH):
                np.testing.assert_array_equal(compress(samples, .65, d, 0.), samples)
                q = compress(samples, .65, d, .75)
                np.testing.assert_array_equal(q[:4], [[0., 0., 0.], [0., 3., -1.], *samples[2:4]])
                # Choose the knee in boundary units for a known point on the ray.
                c = .25 * b16_capacity.capacity(0., 100., gamut)
                jb = 100. * np.exp2(4. * d * (.5 - .2))
                k = c / b16_capacity.capacity(0., jb, gamut)
                p = np.array([[100., c, 0.]])
                np.testing.assert_array_equal(compress(p, k + 1.e-10, d, 1.), p)
                np.testing.assert_allclose(compress(p, k - 1.e-10, d, 1.), p, atol=1.e-8)

    def test_fixed_shoulder_preserves_the_previous_reset(self):
        ratio = np.array([.1, .65, .8, 1., 2., 1.e6])
        cb = b16_capacity.capacity(0., 40.)
        p = np.stack((np.full_like(ratio, 40.), ratio * cb, np.zeros_like(ratio)), axis=1)
        result = np.asarray(b22_capacity.compress(p, .65, 0., 1.))
        np.testing.assert_array_equal(result[:, 0], 40.)
        np.testing.assert_allclose(result[3, 1] / cb, .65 + .35 * .25)
        x = np.maximum(ratio - .65, 0.) / .35
        expected = np.minimum(.65, ratio) + .35 * x / (1. + 2. * np.sqrt(x) + x)
        np.testing.assert_allclose(result[:, 1] / cb, expected, rtol=1.e-12)
        self.assertTrue(np.all(np.diff(result[:, 1]) > 0.))
        self.assertTrue(np.all(result[:, 1] <= cb))

    def test_shoulder_slope_and_extreme_ratios(self):
        slope = jax.grad(b22_capacity._shoulder)
        self.assertEqual(float(slope(0., 1.)), 1.)
        self.assertEqual(float(slope(1., 1.)), .125)
        retained = b22_capacity._shoulder(jnp.array([1.e-200, 1.e200, 0.]), jnp.array([1.e200, 1.e-200, 0.]))
        np.testing.assert_array_equal(retained, [1.e-200, 1.e-200, 0.])

    def test_signed_fairground_source(self):
        # SRIC_hdm-vmlab-hdr.01018.exr at (679, 843) in ungraded XYZ D65.
        xyz = np.array([2.29702234, -.165475994, 17.48924255])
        point = chart.enter(linear.XYZ_D65_TO_AP1 @ xyz)
        self.assertAlmostEqual(float(point[0]), -13.28, delta=.02)
        for d in (-.35, 0., .35):
            q = b22_capacity.compress(point, .55, d, .72)
            self.assertTrue(np.isfinite(q).all())
            self.assertLess(float(q[0]), 0.)
            self.assertLess(float(jnp.linalg.norm(q[1:])), float(jnp.linalg.norm(point[1:])))
            self.assertLessEqual(float((q[0] / point[0] - 1.) * d), 0.)

    def test_finite_gradients_and_trainable_resets(self):
        p = jnp.array([[0., 0., 0.], [0., 12., -4.], [100., 0., 0.],
                       [1.e-6, 20., -10.], [50., 180., 30.]])
        grad = jax.jit(jax.grad(lambda points, sliders: b22_capacity.compress(points, *sliders).sum(),
                                argnums=(0, 1)))
        for sliders in ([.65, 0., 0.], [0., LOW, .8], [.99999, HIGH, 1.], [.65, 0., .7]):
            dp, ds = grad(p, jnp.array(sliders))
            self.assertTrue(np.isfinite(dp).all() and np.isfinite(ds).all())
            self.assertGreater(abs(ds[2]), 1.e-6)
        self.assertGreater(abs(ds[0]), 1.e-6)
        self.assertGreater(abs(ds[1]), 1.e-6)
