"""The precision study compares stored open colors, with identical parameter rounding."""
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import jmh_black_toe_model as model, jmh_shadow as sh
from color_tools.perceptual_grade_lut_fit import jmh_six_precision as audit, ok_jmh


class PrecisionTests(unittest.TestCase):
    def test_signed_and_zero_ulp_neighbors(self):
        x = np.asarray([[-.5, 0., 1.], [1024., -1., -1.e-20]], np.float32)
        around = audit.neighbors(x)
        self.assertEqual(around.dtype, np.float32)
        self.assertEqual(around.shape, (2, 6, 3))
        np.testing.assert_array_equal((around != x[:, None]).sum(axis=-1), np.ones((2, 6)))
        for i in range(3):
            np.testing.assert_array_equal(around[:, i, i], np.nextafter(x[:, i], np.float32(np.inf)))
            np.testing.assert_array_equal(around[:, i + 3, i], np.nextafter(x[:, i], np.float32(-np.inf)))
        with self.assertRaises(ValueError):
            audit.neighbors(x.astype(float))

    def test_relative_error_and_zero_crossing(self):
        x = np.array([[.25, -3., 0.]])
        self.assertAlmostEqual(audit.error(x, x + [0., 1., .1])[0], .25)
        with self.assertRaises(ValueError):
            audit.error(x, x * np.nan)
        cone = np.array([[0., 1., -.5]])
        measured, relative = audit.cones(cone @ ok_jmh._TO_AP1.T)
        np.testing.assert_allclose(measured, cone, atol=1.e-14)
        self.assertLess(relative[0, 0], 1.e-14)
        self.assertTrue(np.all(relative[0, 1:] > .1))

    def test_both_paths_share_rounded_source_and_controls(self):
        theta, scene = np.array([1.2]), np.array([[.1, -.2, .3]])
        t, x = theta.astype(np.float32), scene.astype(np.float32)

        def evaluate(p, rgb, *, design, inverse=False):
            self.assertEqual(p.dtype, np.float64)
            self.assertEqual(rgb.dtype, np.float64)
            np.testing.assert_array_equal(p, t)
            if not inverse:
                np.testing.assert_array_equal(rgb, x)
            return rgb / p if inverse else rgb * p

        kernels = (lambda p, rgb: rgb * p + np.float32(.2),
                   lambda p, rgb: rgb / p - np.float32(.3), None)
        with patch.object(audit.ok_pair, "_grade", evaluate):
            source, exact, opened, errors = audit.replay(None, kernels, theta, scene)
        np.testing.assert_array_equal(source, x)
        np.testing.assert_array_equal(exact, x.astype(float) * t.astype(float))
        np.testing.assert_array_equal(opened, kernels[0](t, x))
        self.assertLess(errors["rounded64"][0], 1.e-15)
        self.assertLess(errors["cast"][0], 1.e-7)
        self.assertGreater(errors["forward32"][0], .1)
        self.assertGreater(errors["inverse32"][0], .2)
        np.testing.assert_array_equal(errors["full32"], audit.error(x, kernels[1](t, opened)))

    def test_inverse_trace_uses_the_same_stage_boundaries(self):
        d = model.design(audit.KEY)
        theta = sh.parameters(d, sh.mixed(d))
        x = np.array([[.18, .19, .21], [1., -.5, .3], [-.01, .03, .02]])
        opened, forward = audit.trace(theta, x, design=d)
        restored, backward = audit.trace(theta, opened, design=d, inverse=True)
        np.testing.assert_allclose(restored, x, atol=1.e-9)
        for name in ("linear", "enter", *d.order):
            np.testing.assert_allclose(forward[name], backward[name], rtol=1.e-9, atol=1.e-9)
