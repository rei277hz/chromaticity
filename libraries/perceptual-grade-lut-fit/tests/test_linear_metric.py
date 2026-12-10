import unittest

import jax
import numpy as np
from colour.models import log_encoding_Cineon
from color_tools.perceptual_grade_lut_fit import linear, metric


class LinearTests(unittest.TestCase):
    def test_cineon_coordinates_and_acescg_white(self):
        neutral_codes = np.array([0., 95. / 1023., 685. / 1023., 1.])
        ap1 = linear.cineon_to_ap1(np.repeat(neutral_codes[:, None], 3, axis=1))
        np.testing.assert_allclose(ap1[1], 0., atol=1e-15)
        np.testing.assert_allclose(ap1[2], 1., atol=3e-15)
        self.assertTrue(np.all(ap1[0] < 0.))
        self.assertTrue(np.all(ap1[-1] > 1.))
        np.testing.assert_allclose(linear.AP1_TO_XYZ_D65 @ np.ones(3), linear.WHITE_XYZ)

        codes = np.array([[0., .11, .92], [.7, 1., .02], [.31, .95, .5]])
        scene = linear.cineon_to_ap1(codes)
        xyz = scene @ linear.AP1_TO_XYZ_D65.T
        rec709 = np.linalg.solve(linear.REC709_TO_XYZ_D65, xyz.T).T
        np.testing.assert_allclose(log_encoding_Cineon(rec709), codes, atol=3e-13)

    def test_parameters_and_projected_white(self):
        np.testing.assert_allclose(linear.linear_matrix(linear.DEFAULTS), np.eye(3), atol=1e-14)
        theta = np.array([-1.25, .314, .312, .75, -.5, -30., 50., -101., 160.])
        for white in [(.314, .312), (0., 0.), (.9, 0.), (.9, .9)]:
            with self.subTest(white=white):
                theta[1:3] = white
                expected = linear.reference_matrix(theta)
                np.testing.assert_allclose(linear.linear_matrix(theta), expected,
                                           rtol=4e-12, atol=2e-11)
                effective = linear.from_unit(linear.to_unit(theta))
                np.testing.assert_allclose(linear.linear_matrix(effective), expected,
                                           rtol=4e-12, atol=2e-11)
        unit = np.linspace(.11, .89, 9)
        np.testing.assert_allclose(linear.to_unit(linear.from_unit(unit)), unit, atol=2e-15)

    def test_nine_reset_matrix_partials(self):
        jacobian = jax.jacfwd(linear.linear_matrix)(linear.DEFAULTS)
        for i, name in enumerate(linear.NAMES):
            with self.subTest(name=name):
                step = (linear.UPPER[i] - linear.LOWER[i]) * 1e-6
                delta = np.zeros(9)
                delta[i] = step
                expected = (linear.reference_matrix(linear.DEFAULTS + delta) -
                            linear.reference_matrix(linear.DEFAULTS - delta)) / (2. * step)
                self.assertGreater(np.linalg.norm(jacobian[..., i]), 1e-4)
                np.testing.assert_allclose(jacobian[..., i], expected, rtol=3e-8, atol=2e-9)


class MetricTests(unittest.TestCase):
    def test_black_white_chromatic_and_neutral_coordinates(self):
        primaries = np.eye(3)
        grays = np.array([[v] * 3 for v in [0., 1e-10, .18, 1.]])
        rgb = np.vstack((primaries, grays, np.random.default_rng(20).random((64, 3))))
        np.testing.assert_allclose(metric.ucs(rgb), metric.reference_ucs(rgb),
                                   rtol=2e-12, atol=3e-12)
        np.testing.assert_array_equal(np.asarray(metric.ucs(grays))[:, 1:], np.zeros((4, 2)))
        np.testing.assert_allclose(metric.ucs(np.ones(3)), [100., 0., 0.], atol=2e-12)
        np.testing.assert_array_equal(metric.ucs(np.zeros(3)), np.zeros(3))

    def test_metric_jacobian(self):
        rgb = np.array([.18, .15, .31])
        delta = 1e-6
        expected = np.stack([
            (metric.reference_ucs(rgb + d) - metric.reference_ucs(rgb - d)) / (2. * delta)
            for d in np.eye(3) * delta
        ], axis=1)
        np.testing.assert_allclose(jax.jacrev(metric.ucs)(rgb), expected, rtol=2e-7, atol=2e-7)
        gray_jacobian = jax.jacrev(metric.ucs)(np.full(3, .18))
        self.assertTrue(np.isfinite(gray_jacobian).all())
        self.assertGreater(np.linalg.norm(gray_jacobian[1:]), 1.)
        np.testing.assert_array_equal(jax.jacrev(metric.ucs)(np.zeros(3)), np.zeros((3, 3)))
