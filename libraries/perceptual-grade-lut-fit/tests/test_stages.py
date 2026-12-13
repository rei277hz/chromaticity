import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import stages


class StageTests(unittest.TestCase):
    samples = np.array([[0., 0., 0.], [0., 3., -4.], [-7., 1.2, 4.],
                        [10., 0., 0.], [25., -8., 9.], [45., 20., -28.],
                        [85., 3., 75.], [130., 22., 38.], [340., 80., -150.]])
    sliders = np.array([2., -1.5, -4., 7., 9., -3., 12., 7.5, .43,
                        .72, .36, .7, -.55, .55, 1.35, .23, .91, .2, 1.18])

    def test_reference_on_signed_chart_and_tone_landmarks(self):
        landmarks = np.column_stack((stages._ANCHORS, np.zeros((5, 2))))
        samples = np.vstack((self.samples, landmarks))
        for sliders in (stages.DEFAULTS, self.sliders):
            actual = stages.apply(samples, sliders)
            expected = stages.reference_apply(samples, sliders)
            np.testing.assert_allclose(actual, expected, atol=4e-13, rtol=3e-14)
            np.testing.assert_allclose(stages.output(actual, sliders),
                                       stages.reference_output(expected, sliders),
                                       atol=8e-13, rtol=3e-14)
        np.testing.assert_array_equal(stages.apply(samples, stages.DEFAULTS), samples)

    def test_ordered_compression_and_physical_limits(self):
        sliders = stages.DEFAULTS.copy()
        sliders[-4:] = [0., .7, .5, .9]
        samples = np.array([[0., 5., -1.], [0., 0., 0.], [-5., 2.5, 0.],
                            [5., 0., -2.4], [5., 2.000001, 1.5], [5., 1.e8, 0.]])
        result = np.asarray(stages.output(samples, sliders))
        np.testing.assert_allclose(result, stages.reference_output(samples, sliders), atol=5e-14)
        np.testing.assert_array_equal(result[0], 0.)
        np.testing.assert_array_equal(result[1:4], samples[1:4])
        self.assertLess(result[5, 1], 4.5)
        self.assertGreater(result[5, 1], 4.49999)

        sliders[-4] = 1.
        self.assertEqual(stages.to_unit(sliders)[-4], 1.)
        joint = np.asarray(stages.output(samples, sliders))
        np.testing.assert_allclose(joint, stages.reference_output(samples, sliders), atol=5e-14)
        self.assertLess(joint[-1, 1], result[-1, 1])
        self.assertAlmostEqual(joint[-1, 0], .1 * samples[-1, 0])

    def test_ordered_native_parameter_mapping(self):
        dimension = len(stages.NAMES)
        for unit in (np.zeros(dimension), np.ones(dimension), stages.to_unit(self.sliders),
                     np.random.default_rng(306).random(dimension)):
            native = np.asarray(stages.from_unit(unit))
            self.assertTrue(np.all(stages.LOWER <= native) and np.all(native <= stages.UPPER))
            self.assertLess(native[-2], native[-1])
            np.testing.assert_allclose(stages.from_unit(stages.to_unit(native)), native,
                                       rtol=4e-14, atol=4e-14)
        invalid = self.sliders.copy()
        invalid[-2:] = .8
        with self.assertRaises(ValueError):
            stages.to_unit(invalid)
        np.testing.assert_allclose(stages.from_unit(stages.to_unit(stages.DEFAULTS)),
                                   stages.DEFAULTS, atol=2e-14)

    def test_all_native_gradients_against_reference_perturbations(self):
        weights = np.random.default_rng(706).normal(size=self.samples.shape)

        def loss(theta):
            return jnp.sum(weights * stages.output(stages.apply(self.samples, theta), theta))

        def score(theta):
            return np.sum(weights * stages.reference_output(
                stages.reference_apply(self.samples, theta), theta))

        for theta in (self.sliders, stages.DEFAULTS):
            gradient = np.asarray(jax.grad(loss)(theta))
            step = 1.e-5
            expected = [(score(theta + delta) - score(theta - delta)) / (2. * step)
                        for delta in np.eye(len(theta)) * step]
            np.testing.assert_allclose(gradient, expected, atol=6.e-7, rtol=4.e-6)
            if theta is self.sliders:
                self.assertTrue(np.all(np.abs(gradient) > 1.e-5), gradient)
