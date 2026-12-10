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
            for levels in ([1.2, 16, 242, 1300, 1.6], [49.98, 49.99, 50., 100., 10.]):
                with self.subTest(fit=fit, levels=levels):
                    sliders = np.asarray([*levels, fit])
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
            np.testing.assert_array_equal(tone.apply(self.samples, [*tone.DEFAULTS[:5], fit]), self.samples)

    def test_legal_solver_box(self):
        rng = np.random.default_rng(476)
        points = np.vstack([np.zeros(6), np.ones(6), [1, 0, 0, 0, 0, 0],
                            rng.uniform(size=(8, 6)), tone.to_unit(tone.DEFAULTS)])
        for unit in points:
            theta = np.asarray(tone.from_unit(unit))
            self.assertTrue(np.all(np.diff(theta[:4]) > 0.))
            np.testing.assert_allclose(tone.to_unit(theta), unit, atol=3e-14)
        with self.assertRaises(ValueError):
            tone.to_unit([40., 30., 203., 1000., 0., 0.])

    def test_fractional_fit_and_continuous_derivatives(self):
        theta = np.array([1., 25., 250., 1200., .6, .37])
        weights = np.array([.4, .2, -.3])

        def loss(parameters):
            return jnp.sum(tone.apply(self.samples, parameters) @ weights)

        observed = np.asarray(jax.grad(loss)(theta))
        step = np.array([.0001, .0005, .001, .003, .00001, .00001])
        expected = []
        for delta in np.diag(step):
            above = tone.reference_apply(self.samples, theta + delta)
            below = tone.reference_apply(self.samples, theta - delta)
            expected.append(np.sum((above - below) @ weights) / (2 * delta.sum()))
        np.testing.assert_allclose(observed, expected, rtol=1e-5, atol=5e-7)

    def test_black_threshold_feasible_side(self):
        # The native nits derivative can be singular at zero. In normalized
        # J threshold units it has a finite, nonzero one-sided limit.
        start = tone.to_unit([1., 25., 250., 1200., 0., .37])

        def loss(z):
            chart = tone.apply(self.samples, tone.from_unit(z), black_j=tone.black_from_unit(z[4]))
            return jnp.sum(chart)

        actual = np.asarray(jax.grad(loss)(start))
        self.assertTrue(np.isfinite(actual).all())
        step = 1e-7
        displaced = start.copy()
        displaced[4] += step
        expected = (float(loss(displaced)) - float(loss(start))) / step
        self.assertGreater(abs(expected), 1e-4)
        self.assertAlmostEqual(actual[4], expected, delta=1e-3)
