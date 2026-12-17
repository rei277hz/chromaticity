import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import ap1_guard, stages


class StageTests(unittest.TestCase):
    samples = np.array([[0., 0., 0.], [0., 3., -4.], [-7., 1.2, 4.],
                        [10., 0., 0.], [25., -8., 9.], [45., 20., -28.],
                        [85., 3., 75.], [130., 22., 38.], [340., 80., -150.]])
    sliders = np.array([2., -1.5, -4., 7., 9., -3., 12., 7.5, .43,
                        .72, .36, .7, -.55, .55, 1.35])

    def test_reference_on_signed_chart_and_tone_landmarks(self):
        landmarks = np.column_stack((stages._ANCHORS, np.zeros((5, 2))))
        samples = np.vstack((self.samples, landmarks))
        for sliders in (stages.DEFAULTS, self.sliders):
            actual = stages.apply(samples, sliders)
            expected = stages.reference_apply(samples, sliders)
            np.testing.assert_allclose(actual, expected, atol=4e-13, rtol=3e-14)
            np.testing.assert_allclose(stages.output(actual),
                                       stages.reference_output(expected),
                                       atol=8e-13, rtol=3e-14)
        np.testing.assert_array_equal(stages.apply(samples, stages.DEFAULTS), samples)

    def test_native_parameter_mapping(self):
        dimension = len(stages.NAMES)
        self.assertEqual(dimension, 15)
        for unit in (np.zeros(dimension), np.ones(dimension), stages.to_unit(self.sliders),
                     np.random.default_rng(306).random(dimension)):
            native = np.asarray(stages.from_unit(unit))
            self.assertTrue(np.all(stages.LOWER <= native) and np.all(native <= stages.UPPER))
            np.testing.assert_allclose(stages.from_unit(stages.to_unit(native)), native,
                                       rtol=4e-14, atol=4e-14)
        for name, value in (("adaptance_half_influence_saturation", .01),
                            ("saturation_contrast", 4.01), ("tone_crossover_width", np.nan)):
            invalid = stages.DEFAULTS.copy()
            invalid[stages.NAMES.index(name)] = value
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                stages.to_unit(invalid)
        with self.assertRaises(ValueError):
            stages.to_unit(np.r_[stages.DEFAULTS, .4, 2., 0., 10., 985.])
        np.testing.assert_allclose(stages.from_unit(stages.to_unit(stages.DEFAULTS)),
                                   stages.DEFAULTS, atol=2e-14)

    def test_all_native_gradients_against_reference_perturbations(self):
        weights = np.random.default_rng(706).normal(size=self.samples.shape)

        def loss(theta):
            return jnp.sum(weights * stages.output(stages.apply(self.samples, theta)))

        def score(theta):
            return np.sum(weights * stages.reference_output(
                stages.reference_apply(self.samples, theta)))

        for source_theta in (self.sliders, stages.DEFAULTS):
            theta = source_theta.copy()
            gradient = np.asarray(jax.grad(loss)(theta))
            step = 1.e-5
            expected = [(score(theta + delta) - score(theta - delta)) / (2. * step)
                        for delta in np.eye(len(theta)) * step]
            np.testing.assert_allclose(gradient, expected, atol=6.e-7, rtol=4.e-6)
            if source_theta is self.sliders:
                active = np.abs(expected) > 1.e-5
                self.assertTrue(np.all(np.abs(gradient[active]) > 1.e-5), gradient)
