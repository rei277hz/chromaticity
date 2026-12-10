import unittest

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import ap1_guard, chart


def physical(rgb):
    return chart.reference_close(chart.reference_enter(np.asarray(rgb, dtype=np.float64)))


class AP1ProjectionTests(unittest.TestCase):
    def test_legal_face_projections_and_tips(self):
        faces = np.array([[0, 8, 4], [9, 0, 2], [3, 6, 0],
                          [1024, 307, 154], [205, 1024, 512], [160, 319, 1024],
                          [0, 0, 512], [1024, 75, 1024]], dtype=float)
        source = physical(faces)
        source[:, 1:] *= 1.7
        projected = np.asarray(jax.jit(ap1_guard.apply)(source))
        np.testing.assert_allclose(projected, faces, rtol=4e-11, atol=3e-10)
        np.testing.assert_allclose(projected, ap1_guard.reference_apply(source), rtol=4e-11, atol=3e-10)
        self.assertTrue(np.all((projected >= 0.) & (projected <= 1024.)))

        interior = np.array([[1e-10, 1e-10, 1e-10], [0.1, .6, .01], [8., 80., 1.], [1023., 1020., 1001.]])
        np.testing.assert_allclose(ap1_guard.apply(physical(interior)), interior, atol=6e-11, rtol=2e-12)
        white = chart.reference_model().boundary.white
        endpoints = np.array([[-14., 8., 9.], [0., 80., 0.], [1.1 * white, 5., -1.]])
        expected = np.array([[0.] * 3, [0.] * 3, [1024.] * 3])
        np.testing.assert_array_equal(ap1_guard.apply(endpoints), expected)
        gradients = jax.vmap(jax.jacrev(ap1_guard.apply))(endpoints)
        np.testing.assert_array_equal(gradients, np.zeros((3, 3, 3)))

    def test_implicit_active_face_derivative(self):
        faces = [[0., 8., 4.], [9., 0., 2.], [3., 6., 0.],
                 [1024., 307., 154.], [205., 1024., 512.], [160., 319., 1024.]]
        source = physical(faces)
        source[:, 1:] *= 1.45
        jacobians = np.asarray(jax.jit(jax.vmap(jax.jacrev(ap1_guard.apply)))(source))
        step = 1e-4
        finite = np.stack([(ap1_guard.reference_apply(source + d) - ap1_guard.reference_apply(source - d))
                           / (2 * step) for d in np.eye(3) * step], axis=-1)
        np.testing.assert_allclose(jacobians, finite, rtol=2e-6, atol=3e-7)
        np.testing.assert_allclose(jacobians[np.arange(6), np.arange(6) % 3], 0., atol=1e-11)
        # Farther travel along a rejected ray cannot move its point on the cube.
        np.testing.assert_allclose(np.einsum("nij,nj->ni", jacobians[:, :, 1:], source[:, 1:]),
                                   0., atol=1e-9)
        tied = physical([[1024, 1024, 32], [0, 0, 900]])
        tied[:, 1:] *= 1.2
        self.assertTrue(np.isfinite(jax.vmap(jax.jacrev(ap1_guard.apply))(tied)).all())
