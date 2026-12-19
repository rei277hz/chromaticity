import unittest

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import ap1_guard, chart


def physical(rgb):
    return chart.reference_close(chart.reference_enter(np.asarray(rgb, dtype=np.float64)))


class AP1OutputTests(unittest.TestCase):
    def test_signed_inputs_and_unbounded_highlights(self):
        rgb = np.array([[0., 0., 0.], [1., -.2, .3], [-1., -.1, -.8], [2000., 900., 600.]])
        source = physical(rgb)
        actual = np.asarray(jax.jit(ap1_guard.apply)(source))
        np.testing.assert_allclose(actual, np.maximum(rgb, 0.), rtol=4e-11, atol=3e-10)
        np.testing.assert_allclose(actual, ap1_guard.reference_apply(source), rtol=4e-11, atol=3e-10)
        self.assertTrue(np.isfinite(jax.vmap(jax.jacrev(ap1_guard.apply))(source)).all())

    def test_rgb_derivative(self):
        faces = [[0., 8., 4.], [9., 0., 2.], [3., 6., 0.],
                 [1024., 307., 154.], [205., 1024., 512.], [160., 319., 1024.]]
        source = physical(faces)
        source[:, 1:] *= 1.45
        jacobians = np.asarray(jax.jit(jax.vmap(jax.jacrev(ap1_guard.apply)))(source))
        step = 1e-4
        finite = np.stack([(ap1_guard.reference_apply(source + d) - ap1_guard.reference_apply(source - d))
                           / (2 * step) for d in np.eye(3) * step], axis=-1)
        np.testing.assert_allclose(jacobians, finite, rtol=2e-6, atol=3e-7)
        tied = physical([[1024, 1024, 32], [0, 0, 900]])
        tied[:, 1:] *= 1.2
        self.assertTrue(np.isfinite(jax.vmap(jax.jacrev(ap1_guard.apply))(tied)).all())
