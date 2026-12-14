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
                        .72, .36, .7, -.55, .55, 1.35, .23, .4, .2, 1.18])

    def test_reference_on_signed_chart_and_tone_landmarks(self):
        landmarks = np.column_stack((stages._ANCHORS, np.zeros((5, 2))))
        samples = np.vstack((self.samples, landmarks))
        for sliders in (stages.DEFAULTS, self.sliders):
            actual = stages.apply(samples, sliders)
            expected = stages.reference_apply(samples, sliders)
            np.testing.assert_allclose(actual, expected, atol=4e-13, rtol=3e-14)
            for curve in ("rational", "exponential"):
                np.testing.assert_allclose(
                    stages.output(actual, sliders, curve),
                    stages.reference_output(expected, sliders, curve),
                    atol=8e-13, rtol=3e-14)
        np.testing.assert_array_equal(stages.apply(samples, stages.DEFAULTS), samples)

    def test_saturation_amount_curves_are_continuous_and_monotone(self):
        theta = stages.DEFAULTS.copy()
        theta[-2:] = [.4, 0.]
        saturation = np.array([0., .2, .4, .400001, .6, 1., 10., 1.e6])
        ja = np.full_like(saturation, 100.)
        a = saturation * ja / np.sqrt(1. + .25**2)
        points = np.column_stack((ja, a, -.25 * a))
        for curve in ("rational", "exponential"):
            identity = np.asarray(stages.output(points, theta, curve))
            np.testing.assert_array_equal(identity, points)
            outputs = []
            for amount in (0., .5, 2., 4.):
                controls = theta.copy()
                controls[-1] = amount
                result = np.asarray(stages.output(points, controls, curve))
                np.testing.assert_allclose(
                    result, stages.reference_output(points, controls, curve),
                    rtol=1.e-10, atol=3e-13)
                np.testing.assert_array_equal(result[:, 0], ja)
                np.testing.assert_allclose(result[1:, 2] / result[1:, 1], -.25, atol=2e-15)
                outputs.append(np.hypot(result[:, 1], result[:, 2]) / ja)
            outputs = np.asarray(outputs)
            self.assertTrue(np.all(np.diff(outputs[:, 3:], axis=0) <= 1.e-14))
            np.testing.assert_allclose(outputs[:, :3], np.tile(saturation[:3], (4, 1)),
                                       atol=5e-13)
            np.testing.assert_allclose(outputs[2, -1], .9, atol=2.e-6)

        zero_energy = np.array([[0., 5., -2.]])
        np.testing.assert_array_equal(stages.output(zero_energy, theta, "rational"), zero_energy)
        theta[-1] = 2.
        for curve in ("rational", "exponential"):
            np.testing.assert_array_equal(stages.output(zero_energy, theta, curve), np.zeros_like(zero_energy))

        def exponential_channel(amount):
            controls = jnp.asarray(theta).at[-1].set(amount)
            return stages.output(jnp.asarray(points[5:6]), controls, "exponential")[0, 1]

        derivative = jax.grad(exponential_channel)(0.)
        forward_difference = (exponential_channel(1.e-6) - exponential_channel(0.)) / 1.e-6
        self.assertTrue(np.isfinite(derivative))
        np.testing.assert_allclose(derivative, forward_difference, rtol=2.e-6, atol=1.e-7)

    def test_density_knee_curve_and_after_variants(self):
        settings = stages.DEFAULTS.copy()
        settings[stages.NAMES.index("subtractive_density")] = .7
        settings[stages.NAMES.index("density_knee")] = .4
        saturation = np.array([.2, .4, .400001, .8, 1.])
        samples = np.column_stack((np.full(len(saturation), 40.), 40. * saturation,
                                  np.zeros_like(saturation)))
        after = np.asarray(stages.apply(samples, settings))
        np.testing.assert_allclose(after, stages.reference_apply(samples, settings), atol=2e-12)

        weight = -np.expm1(-np.maximum(saturation - .4, 0.)**2 / .4**2)
        gain = 10. ** (-.7 * weight)
        np.testing.assert_allclose(after[:, 0], 40. * gain, atol=2e-13)
        np.testing.assert_array_equal(after[:2, 0], 40.)
        self.assertEqual(weight[1], 0.)
        derivative = jax.grad(lambda s: stages._density(
            jnp.array([[40., 40. * s, 0.]]), .7, .4)[0, 0])(.4)
        self.assertEqual(float(derivative), 0.)
        self.assertGreater(weight[3], weight[2])
        self.assertGreater(weight[4], weight[3])
        inverse = np.asarray(stages._density(jnp.asarray(after), -.7, .4))
        np.testing.assert_allclose(inverse, samples, rtol=2e-13, atol=2e-13)

        gradual_weight = np.maximum(saturation - .4, 0.)**2 / (
            .4**2 + np.maximum(saturation - .4, 0.)**2)
        gradual_gain = 10. ** (-.7 * gradual_weight)
        gradual_after = np.asarray(stages.apply(samples, settings, density_gradual=True))
        np.testing.assert_allclose(gradual_after, stages.reference_apply(
            samples, settings, density_gradual=True), atol=2e-12)
        np.testing.assert_allclose(gradual_after[:, 0], 40. * gradual_gain, atol=2e-13)
        np.testing.assert_array_equal(gradual_after[:2, 0], 40.)
        self.assertLess(gradual_weight[3], weight[3])
        self.assertLess(gradual_weight[4], weight[4])
        gradual_derivative = jax.grad(lambda s: stages._density(
            jnp.array([[40., 40. * s, 0.]]), .7, .4, gradual=True)[0, 0])(.4)
        self.assertEqual(float(gradual_derivative), 0.)
        extreme = np.array([[np.finfo(np.float64).tiny, 1., 0.]])
        gradual_extreme = np.asarray(stages._density(
            jnp.asarray(extreme), .7, .4, gradual=True))
        gradual_extreme_reference = stages._density_numpy(extreme, .7, .4, gradual=True)
        self.assertTrue(np.isfinite(gradual_extreme).all())
        np.testing.assert_allclose(gradual_extreme[:, 1:], gradual_extreme_reference[:, 1:],
                                   rtol=2e-14, atol=0.)
        np.testing.assert_allclose(gradual_extreme[0, 1], 10. ** -.7, rtol=2e-14)
        inverse_gradual = np.asarray(stages._density(
            jnp.asarray(gradual_after), -.7, .4, gradual=True))
        np.testing.assert_allclose(inverse_gradual, samples, rtol=2e-13, atol=2e-13)

        order_settings = settings.copy()
        order_settings[stages.NAMES.index("saturation_contrast")] = 2.
        order_settings[stages.NAMES.index("shadow_chroma")] = 1.
        fast_after = np.asarray(stages.apply(samples, order_settings))
        gradual_after = np.asarray(stages.apply(samples, order_settings, density_gradual=True))
        np.testing.assert_allclose(fast_after, stages.reference_apply(samples, order_settings), atol=2e-12)
        np.testing.assert_allclose(gradual_after, stages.reference_apply(
            samples, order_settings, density_gradual=True), atol=2e-12)
        self.assertGreater(np.max(abs(fast_after - gradual_after)), .01)

        changed = settings.copy()
        changed[-2:] = [.7, 1.8]
        np.testing.assert_array_equal(stages.apply(samples, changed), after)

    def test_ordered_native_parameter_mapping(self):
        dimension = len(stages.NAMES)
        self.assertEqual(stages.DEFAULTS[stages.NAMES.index("subtractive_density")], 0.)
        self.assertEqual(stages.DEFAULTS[stages.NAMES.index("density_knee")], .4)
        self.assertEqual(stages.DEFAULTS[stages.NAMES.index("saturation_knee")], .4)
        self.assertEqual(stages.DEFAULTS[stages.NAMES.index("saturation_compression_amount")], 2.)
        self.assertEqual(stages.UPPER[stages.NAMES.index("saturation_knee")], 2.)
        self.assertEqual(stages.UPPER[stages.NAMES.index("saturation_compression_amount")], 4.)
        for unit in (np.zeros(dimension), np.ones(dimension), stages.to_unit(self.sliders),
                     np.random.default_rng(306).random(dimension)):
            native = np.asarray(stages.from_unit(unit))
            self.assertTrue(np.all(stages.LOWER <= native) and np.all(native <= stages.UPPER))
            np.testing.assert_allclose(stages.from_unit(stages.to_unit(native)), native,
                                       rtol=4e-14, atol=4e-14)
        for name, value in (("saturation_knee", -0.01), ("saturation_knee", 2.01),
                            ("saturation_compression_amount", -0.01),
                            ("saturation_compression_amount", 4.01)):
            invalid = stages.DEFAULTS.copy()
            invalid[stages.NAMES.index(name)] = value
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                stages.to_unit(invalid)
        amount_index = stages.NAMES.index("subtractive_density")
        for amount in (-1., 1.):
            native = stages.DEFAULTS.copy()
            native[amount_index] = amount
            np.testing.assert_allclose(stages.from_unit(stages.to_unit(native)), native, atol=2e-14)
        for amount in (-1.01, 1.01):
            invalid = stages.DEFAULTS.copy()
            invalid[amount_index] = amount
            with self.assertRaises(ValueError):
                stages.to_unit(invalid)
        np.testing.assert_allclose(stages.from_unit(stages.to_unit(stages.DEFAULTS)),
                                   stages.DEFAULTS, atol=2e-14)

    def test_all_native_gradients_against_reference_perturbations(self):
        weights = np.random.default_rng(706).normal(size=self.samples.shape)

        for curve in ("rational", "exponential"):
            def loss(theta):
                return jnp.sum(weights * stages.output(stages.apply(self.samples, theta), theta, curve))

            def score(theta):
                return np.sum(weights * stages.reference_output(
                    stages.reference_apply(self.samples, theta), theta, curve))

            for theta in (self.sliders, stages.DEFAULTS):
                gradient = np.asarray(jax.grad(loss)(theta))
                step = 1.e-5
                expected = [(score(theta + delta) - score(theta - delta)) / (2. * step)
                            for delta in np.eye(len(theta)) * step]
                np.testing.assert_allclose(gradient, expected, atol=6.e-7, rtol=4.e-6)
                if theta is self.sliders:
                    self.assertTrue(np.all(np.abs(gradient) > 1.e-5), gradient)
