import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import tone
from color_tools.perceptual_grade_reference.appearance import Appearance
from color_tools.perceptual_grade_reference.dctl_stages import ToneStage, ToneStageSettings
from color_tools.perceptual_grade_reference.responses import signed_hk


class ToneTests(unittest.TestCase):
    samples = np.array([[0, 0, 0], [.4, 0, 0], [-4, 0, 0], [0, 3.5, -1],
                        [-7, 1.2, 4], [25, -8, 9], [80, 35, 22], [720, 70, 0.]])

    def test_reference_and_jax_curve(self):
        for fit in (-2, -1, 0, 1, 2, -.375, 1.57):
            for levels in ([1.2, 16, 242, 1300, 1.6], [49.98, 49.99, 50., 100., 10.],
                           [.01, .1, 1., 10., 0.]):
                with self.subTest(fit=fit, levels=levels):
                    sliders = np.asarray([*levels, fit, 100.])
                    actual = tone.apply(self.samples, sliders)
                    expected = tone.reference_apply(self.samples, sliders)
                    np.testing.assert_allclose(actual, expected, atol=7e-11, rtol=5e-12)
                    if isinstance(fit, int):
                        stage = ToneStage(ToneStageSettings(input_nits=levels[:4],
                                                           black_compression_nits=levels[4], fit=fit))
                        ja, a, b = self.samples.T
                        q = np.stack((signed_hk(ja, np.hypot(a,b)), a, b), axis=-1)
                        ref = stage.apply(Appearance(q, ja))
                        np.testing.assert_allclose(actual, np.column_stack((ref.ja, ref.q[:, 1:])),
                                                   atol=7e-11, rtol=5e-12)
        for fit in (-2., -.75, 0., .25, 2.):
            for influence in (0., 50., 100.):
                np.testing.assert_array_equal(tone.apply(self.samples, [*tone.DEFAULTS[:5], fit, influence]),
                                              self.samples)

    def test_hk_influence_only_changes_chromatic_tone(self):
        controls = [1.2, 16., 242., 1300., 1.6, .25]
        rows = np.array([[0., 0., 0.], [7., 0., 0.], [7., 9., 12.], [-7., 9., 12.], [0., 9., 12.]])
        outputs = []
        for influence in (0., 50., 100.):
            sliders = [*controls, influence]
            actual = np.asarray(tone.apply(rows, sliders))
            np.testing.assert_allclose(actual, tone.reference_apply(rows, sliders), rtol=5e-12, atol=7e-11)
            np.testing.assert_array_equal(actual[0], rows[0])
            np.testing.assert_allclose(actual[2], actual[3] * [-1., 1., 1.])
            outputs.append(actual)
        off, half, full = outputs
        np.testing.assert_array_equal(half[1], off[1])
        np.testing.assert_array_equal(full[1], off[1])
        np.testing.assert_array_equal(off[4], rows[4])
        np.testing.assert_allclose(off[2], rows[2] * off[1, 0] / rows[1, 0])
        self.assertFalse(np.allclose(off[2], half[2]))
        self.assertFalse(np.allclose(half[2], full[2]))

    def test_legal_solver_box(self):
        rng = np.random.default_rng(476)
        points = np.vstack([np.zeros(7), np.ones(7), [1, 0, 0, 0, 0, 0, 0],
                            rng.uniform(size=(8, 7)), tone.to_unit(tone.DEFAULTS)])
        for unit in points:
            theta = np.asarray(tone.from_unit(unit))
            self.assertTrue(np.all(np.diff(theta[:4]) > 0.))
            np.testing.assert_allclose(tone.to_unit(theta), unit, atol=3e-14)
        minima = np.asarray(tone.from_unit(points[0]))
        np.testing.assert_array_equal(minima[:4], tone.LOWER[:4])
        np.testing.assert_array_equal(tone.LOWER[:4], [.01, .1, 1., 10.])
        np.testing.assert_array_equal(np.asarray(tone.from_unit(points[1]))[:4], tone.UPPER[:4])
        near_minimum = np.array([.01, .1, 1., 10., 0., -2., 0.])
        np.testing.assert_allclose(tone.from_unit(tone.to_unit(near_minimum)), near_minimum)
        with self.assertRaises(ValueError):
            tone.to_unit([0., *near_minimum[1:]])
        for midtones in (30., 40.):
            with self.assertRaises(ValueError):
                tone.to_unit([40., midtones, 203., 1000., 0., 0., 100.])

    def test_ordering_constraint_derivative(self):
        step = 1e-6
        for shadows, constrained in ((.02, False), (5., True)):
            unit = tone.to_unit([shadows, 20., 203., 1000., 1., 0., 100.])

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
        theta = np.array([1., 25., 250., 1200., .6, .37, 50.])
        weights = np.array([.4, .2, -.3])

        def loss(parameters):
            return jnp.sum(tone.apply(self.samples, parameters) @ weights)

        observed = np.asarray(jax.grad(loss)(theta))
        step = np.array([.0001, .0005, .001, .003, .00001, .00001, .0001])
        expected = []
        for delta in np.diag(step):
            above = tone.reference_apply(self.samples, theta + delta)
            below = tone.reference_apply(self.samples, theta - delta)
            expected.append(np.sum((above - below) @ weights) / (2 * delta.sum()))
        np.testing.assert_allclose(observed, expected, rtol=1e-5, atol=5e-7)

    def test_black_threshold_feasible_side(self):
        # The native nits derivative can be singular at zero. In normalized
        # J threshold units it has a finite, nonzero one-sided limit.
        start = tone.to_unit([1., 25., 250., 1200., 0., .37, 50.])

        def loss(z):
            chart = tone.apply(self.samples, tone.from_unit(z), black_j=tone.black_from_unit(z[4]))
            return jnp.sum(chart)

        actual = np.asarray(jax.grad(loss)(start))
        self.assertTrue(np.isfinite(actual).all())
        self.assertTrue(np.isfinite(jax.grad(loss)(jnp.zeros_like(start))).all())
        step = 1e-7
        displaced = start.copy()
        displaced[4] += step
        expected = (float(loss(displaced)) - float(loss(start))) / step
        self.assertGreater(abs(expected), 1e-4)
        self.assertAlmostEqual(actual[4], expected, delta=1e-3)
