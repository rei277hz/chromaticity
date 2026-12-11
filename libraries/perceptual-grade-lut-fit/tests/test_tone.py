import unittest
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import tone
from color_tools.perceptual_grade_reference.appearance import Appearance
from color_tools.perceptual_grade_reference.dctl_stages import ToneStage, ToneStageSettings
from color_tools.perceptual_grade_reference.responses import HK, signed_hk


class ToneTests(unittest.TestCase):
    samples = np.array([[0, 0, 0], [.4, 0, 0], [-4, 0, 0], [0, 3.5, -1],
                        [-7, 1.2, 4], [25, -8, 9], [80, 35, 22], [720, 70, 0.]])

    def test_reference_and_jax_curve(self):
        for fit in (-2, -1, 0, 1, 2, -.375, 1.57):
            for levels in ([1.2, 16, 1300, 1.6], [49.98, 49.99, 203.001, 10.], [.01, .1, 204., 0.]):
                with self.subTest(fit=fit, levels=levels):
                    sliders = np.asarray([*levels, fit])
                    actual = tone.apply(self.samples, sliders)
                    expected = tone.reference_apply(self.samples, sliders)
                    np.testing.assert_allclose(actual, expected, atol=7e-11, rtol=5e-12)
                    if isinstance(fit, int):
                        stage = ToneStage(ToneStageSettings(input_nits=(*levels[:2], 203., levels[2]),
                                                           black_compression_nits=levels[3], fit=fit))
                        ja, a, b = self.samples.T
                        q = np.stack((signed_hk(ja, np.hypot(a,b)), a, b), axis=-1)
                        ref = stage.apply(Appearance(q, ja))
                        np.testing.assert_allclose(actual, np.column_stack((ref.ja, ref.q[:, 1:])),
                                                   atol=7e-11, rtol=5e-12)
        for fit in (-2., -.75, 0., .25, 2.):
            np.testing.assert_array_equal(tone.apply(self.samples, [*tone.DEFAULTS[:-1], fit]), self.samples)

    def test_full_hk_matches_neutral_remap_at_equal_height(self):
        controls = [1.2, 16., 1300., 1.6, .25]
        rows = np.array([[0., 0., 0.], [7., 0., 0.], [7., 9., 12.], [-7., 9., 12.], [0., 9., 12.]])

        def height(chart):
            ja, a, b = chart.T
            return np.hypot(ja, np.sqrt(HK * np.hypot(a, b)))

        neutral = np.column_stack((height(rows), np.zeros((len(rows), 2))))
        actual = np.asarray(tone.apply(rows, controls))
        np.testing.assert_allclose(height(actual), tone.reference_apply(neutral, controls)[:, 0], atol=7e-11)
        np.testing.assert_array_equal(actual[0], rows[0])
        np.testing.assert_allclose(actual[2], actual[3] * [-1., 1., 1.])

    def test_legal_solver_box(self):
        rng = np.random.default_rng(476)
        dimension = len(tone.NAMES)
        corners = list(product((0., 1.), repeat=dimension))
        near_upper = np.full(dimension, np.nextafter(1., 0.))
        points = np.vstack([corners, near_upper, rng.uniform(size=(8, dimension)), tone.to_unit(tone.DEFAULTS)])
        for unit in points:
            theta = np.asarray(tone.from_unit(unit))
            nits = tone.input_nits(theta)
            self.assertEqual(nits[2], 203.)
            self.assertTrue(np.all(np.diff(nits) > 0.))
            np.testing.assert_allclose(tone.to_unit(theta), unit, atol=3e-14)
        minima = np.asarray(tone.from_unit(points[0]))
        np.testing.assert_array_equal(minima, tone.LOWER)
        np.testing.assert_array_equal(tone.from_unit(corners[-1]), tone.UPPER)
        for settings in ([0., .1, 1000., 0., 0.], [40., 30., 1000., 0., 0.],
                         [40., 40., 1000., 0., 0.], [40., 203., 1000., 0., 0.], [1., 25., 203., 0., 0.]):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                tone.to_unit(settings)

    def test_ordering_constraint_derivative(self):
        step = 1e-6
        for shadows, constrained in ((.02, False), (5., True)):
            unit = tone.to_unit([shadows, 20., 1000., 1., 0.])

            def midtones(shadows_unit):
                return tone.from_unit(jnp.asarray(unit).at[0].set(shadows_unit))[1]

            actual = float(jax.grad(midtones)(unit[0]))
            expected = float((midtones(unit[0] + step) - midtones(unit[0] - step)) / (2. * step))
            if constrained:
                self.assertGreater(actual, 0.)
            else:
                self.assertEqual(actual, 0.)
            np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-9)

    def test_fractional_fit_and_continuous_derivatives(self):
        theta = np.array([1., 25., 1200., .6, .37])
        weights = np.array([.4, .2, -.3])

        def loss(parameters):
            return jnp.sum(tone.apply(self.samples, parameters) @ weights)

        observed = np.asarray(jax.grad(loss)(theta))
        step = np.array([.0001, .0005, .003, .00001, .00001])
        expected = []
        for delta in np.diag(step):
            above = tone.reference_apply(self.samples, theta + delta)
            below = tone.reference_apply(self.samples, theta - delta)
            expected.append(np.sum((above - below) @ weights) / (2 * delta.sum()))
        np.testing.assert_allclose(observed, expected, rtol=1e-5, atol=5e-7)

    def test_black_threshold_feasible_side(self):
        # The native nits derivative can be singular at zero. In normalized
        # J threshold units it has a finite, nonzero one-sided limit.
        start = tone.to_unit([1., 25., 1200., 0., .37])

        def loss(z):
            chart = tone.apply(self.samples, tone.from_unit(z), black_j=tone.black_from_unit(z[tone.BLACK_INDEX]))
            return jnp.sum(chart)

        actual = np.asarray(jax.grad(loss)(start))
        self.assertTrue(np.isfinite(actual).all())
        self.assertTrue(np.isfinite(jax.grad(loss)(jnp.zeros_like(start))).all())
        step = 1e-7
        displaced = start.copy()
        displaced[tone.BLACK_INDEX] += step
        expected = (float(loss(displaced)) - float(loss(start))) / step
        self.assertGreater(abs(expected), 1e-4)
        self.assertAlmostEqual(actual[tone.BLACK_INDEX], expected, delta=1e-3)
