import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import ap1_guard, chart, stages


class StageTests(unittest.TestCase):
    samples = np.array([[0., 0., 0.], [0., 3., -4.], [-7., 1.2, 4.],
                        [10., 0., 0.], [25., -8., 9.], [45., 20., -28.],
                        [85., 3., 75.], [130., 22., 38.], [340., 80., -150.]])
    sliders = np.array([2., -1.5, -4., 7., 9., -3., 12., 7.5, .43,
                        .72, .36, .7, -.55, .55, 1.35, .23, .55, 1.18, .24])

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
        theta[stages.NAMES.index("saturation_knee")] = .4
        theta[stages.NAMES.index("saturation_compression_strength")] = 0.
        saturation = np.array([0., .2, .4, .400001, .6, 1., 10., 1.e6])
        ja = np.full_like(saturation, 100.)
        a = saturation * ja / np.sqrt(1. + .25**2)
        points = np.column_stack((ja, a, -.25 * a))
        for curve in ("rational", "exponential"):
            identity = np.asarray(stages.output(points, theta, curve, limit_to_gamut=False))
            np.testing.assert_array_equal(identity, points)
            outputs = []
            for amount in (0., .5, 2., 4.):
                controls = theta.copy()
                controls[stages.NAMES.index("saturation_compression_strength")] = amount
                result = np.asarray(stages.output(points, controls, curve, limit_to_gamut=False))
                np.testing.assert_allclose(
                    result, stages.reference_output(points, controls, curve,
                                                     limit_to_gamut=False),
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
        np.testing.assert_allclose(stages.output(zero_energy, theta, "rational",
                                                 limit_to_gamut=False), zero_energy,
                                   atol=3.e-15, rtol=0.)
        theta[stages.NAMES.index("saturation_compression_strength")] = 2.
        for curve in ("rational", "exponential"):
            np.testing.assert_array_equal(stages.output(zero_energy, theta, curve,
                                                        limit_to_gamut=False),
                                          np.zeros_like(zero_energy))

        def exponential_channel(amount):
            index = stages.NAMES.index("saturation_compression_strength")
            controls = jnp.asarray(theta).at[index].set(amount)
            return stages.output(jnp.asarray(points[5:6]), controls, "exponential",
                                 limit_to_gamut=False)[0, 1]

        derivative = jax.grad(exponential_channel)(0.)
        forward_difference = (exponential_channel(1.e-6) - exponential_channel(0.)) / 1.e-6
        self.assertTrue(np.isfinite(derivative))
        np.testing.assert_allclose(derivative, forward_difference, rtol=2.e-6, atol=1.e-7)

    def test_output_density_follows_saturation_compression(self):
        settings = stages.DEFAULTS.copy()
        settings[stages.NAMES.index("subtractive_density")] = .25
        settings[stages.NAMES.index("saturation_knee")] = .4
        settings[stages.NAMES.index("saturation_compression_strength")] = 2.
        saturation = np.array([.2, .4, .400001, .8, 1.])
        samples = np.column_stack((np.full(len(saturation), 40.), 40. * saturation,
                                  np.zeros_like(saturation)))
        mapped = np.asarray(stages.output(samples, settings, "rational", limit_to_gamut=False))
        expected = stages.reference_output(samples, settings, "rational", limit_to_gamut=False)
        np.testing.assert_allclose(mapped, expected, atol=2e-12)

        output_saturation = np.hypot(mapped[:, 1], mapped[:, 2]) / abs(mapped[:, 0])
        weight = np.clip(1. - output_saturation / saturation, 0., 1.)
        np.testing.assert_allclose(mapped[:, 0] / samples[:, 0], 10. ** (-.25 * weight), atol=2e-13)
        np.testing.assert_array_equal(mapped[:2, 0], samples[:2, 0])
        self.assertGreater(weight[3], 0.)
        self.assertGreater(weight[4], weight[3])

        changed = settings.copy()
        changed[stages.NAMES.index("subtractive_density")] = -.25
        changed[stages.NAMES.index("gamut_softness")] = .45
        np.testing.assert_array_equal(stages.apply(samples, settings), stages.apply(samples, changed))

        # Density is inactive when the explicit saturation shoulder is off,
        # even if gamut mapping remains enabled.
        no_compression = settings.copy()
        no_compression[stages.NAMES.index("saturation_compression_strength")] = 0.
        no_compression[stages.NAMES.index("subtractive_density")] = -.25
        with_zero_density = no_compression.copy()
        with_zero_density[stages.NAMES.index("subtractive_density")] = 0.
        np.testing.assert_allclose(
            stages.output(samples, no_compression, "rational"),
            stages.output(samples, with_zero_density, "rational"),
            atol=1e-12, rtol=1e-12)

    def test_soft_ap1_gamut_mapping_and_density_gradients(self):
        scene = np.array([[1024., 2., 1.], [1., 1024., 2.], [2., 1., 1024.],
                          [1024., 1024., 0.], [0., 1024., 1024.]])
        physical = np.asarray(chart.enter(scene))
        theta = stages.DEFAULTS.copy()
        theta[stages.NAMES.index("subtractive_density")] = .18
        theta[stages.NAMES.index("saturation_knee")] = .3
        theta[stages.NAMES.index("saturation_compression_strength")] = .8
        theta[stages.NAMES.index("gamut_softness")] = .22

        for curve in ("rational", "exponential"):
            actual = np.asarray(stages.output(physical, theta, curve))
            expected = stages.reference_output(physical, theta, curve)
            np.testing.assert_allclose(actual, expected, atol=3.e-6, rtol=2.e-8)
            rgb = np.asarray(ap1_guard.decode(actual))
            self.assertTrue(np.all((rgb >= -1.e-7) & (rgb <= ap1_guard._PEAK + 1.e-7)))

            source_chroma = np.hypot(physical[:, 1], physical[:, 2])
            height = np.abs(physical[:, 0])
            saturation = source_chroma / np.where(height > 0., height, 1.)
            excess = np.maximum(saturation - theta[stages.NAMES.index("saturation_knee")], 0.)
            amount = theta[stages.NAMES.index("saturation_compression_strength")]
            if curve == "rational":
                compressed_excess = excess / (1. + amount * excess)
            else:
                compressed_excess = stages._exponential_rolloff(excess, amount)
            shoulder_saturation = np.minimum(saturation, theta[stages.NAMES.index("saturation_knee")]
                                             + compressed_excess)
            weight = np.clip(1. - shoulder_saturation / np.where(saturation > 0., saturation, 1.),
                             0., 1.)
            gain = 10. ** (-.18 * weight)
            np.testing.assert_allclose(
                actual[:, 0], ap1_guard.reference_soft_lightness(physical[:, 0] * gain,
                                                                 .22, curve),
                rtol=2.e-7, atol=2.e-9)

        weights = np.random.default_rng(509).normal(size=physical.shape)

        def value(settings):
            return float(np.sum(weights * stages.reference_output(
                physical, settings, "rational")))

        def loss(settings):
            return jnp.sum(weights * stages.output(jnp.asarray(physical), settings, "rational"))

        gradient = np.asarray(jax.grad(loss)(jnp.asarray(theta)))
        step = 1.e-5
        for name in ("subtractive_density", "gamut_softness"):
            index = stages.NAMES.index(name)
            delta = np.zeros_like(theta)
            delta[index] = step
            finite = (value(theta + delta) - value(theta - delta)) / (2. * step)
            np.testing.assert_allclose(gradient[index], finite, rtol=3.e-3, atol=3.e-5)

    def test_gamut_switch_and_zero_softness_boundary_clipping(self):
        scene = np.array([[1024., 1024., 0.], [0., 1024., 1024.],
                          [1024., 0., 1024.]])
        physical = np.asarray(chart.enter(scene))
        theta = stages.DEFAULTS.copy()
        theta[stages.NAMES.index("saturation_compression_strength")] = 0.
        theta[stages.NAMES.index("subtractive_density")] = .3

        open_range = np.asarray(stages.output(physical, theta, "rational",
                                              limit_to_gamut=False))
        self.assertLess(np.max(np.abs(open_range - physical)), 1.e-12)
        theta[stages.NAMES.index("subtractive_density")] = 0.
        open_range = np.asarray(stages.output(physical, theta, "rational",
                                              limit_to_gamut=False))
        np.testing.assert_array_equal(open_range, physical)

        clipped = np.asarray(stages.output(physical, theta, "rational", limit_to_gamut=True))
        rgb = np.asarray(ap1_guard.decode(clipped))
        self.assertTrue(np.all((rgb >= -1.e-7) & (rgb <= ap1_guard._PEAK + 1.e-7)))

        theta[stages.NAMES.index("gamut_softness")] = .35
        softened = np.asarray(stages.output(physical, theta, "rational", limit_to_gamut=True))
        self.assertGreater(np.max(np.abs(softened - clipped)), 1.e-5)
        np.testing.assert_array_equal(
            stages.output(physical, theta, "rational", limit_to_gamut=False), physical)

    def test_ordered_native_parameter_mapping(self):
        dimension = len(stages.NAMES)
        self.assertEqual(stages.DEFAULTS[stages.NAMES.index("subtractive_density")], 0.)
        self.assertEqual(stages.DEFAULTS[stages.NAMES.index("saturation_knee")], .4)
        self.assertEqual(stages.DEFAULTS[stages.NAMES.index("saturation_compression_strength")], 2.)
        self.assertEqual(stages.DEFAULTS[stages.NAMES.index("gamut_softness")], 0.)
        density_index = stages.NAMES.index("subtractive_density")
        self.assertEqual(stages.LOWER[density_index], -.3)
        self.assertEqual(stages.UPPER[density_index], .3)
        self.assertEqual(stages.UPPER[stages.NAMES.index("saturation_knee")], 2.)
        self.assertEqual(stages.UPPER[stages.NAMES.index("saturation_compression_strength")], 4.)
        self.assertEqual(stages.LOWER[stages.NAMES.index("gamut_softness")], 0.)
        self.assertEqual(stages.UPPER[stages.NAMES.index("gamut_softness")], .5)
        for unit in (np.zeros(dimension), np.ones(dimension), stages.to_unit(self.sliders),
                     np.random.default_rng(306).random(dimension)):
            native = np.asarray(stages.from_unit(unit))
            self.assertTrue(np.all(stages.LOWER <= native) and np.all(native <= stages.UPPER))
            np.testing.assert_allclose(stages.from_unit(stages.to_unit(native)), native,
                                       rtol=4e-14, atol=4e-14)
        for name, value in (("saturation_knee", -0.01), ("saturation_knee", 2.01),
                            ("saturation_compression_strength", -0.01),
                            ("saturation_compression_strength", 4.01),
                            ("gamut_softness", -.01), ("gamut_softness", .501)):
            invalid = stages.DEFAULTS.copy()
            invalid[stages.NAMES.index(name)] = value
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                stages.to_unit(invalid)
        amount_index = density_index
        for amount in (-.3, .3):
            native = stages.DEFAULTS.copy()
            native[amount_index] = amount
            np.testing.assert_allclose(stages.from_unit(stages.to_unit(native)), native, atol=2e-14)
        for amount in (-.3001, .3001):
            invalid = stages.DEFAULTS.copy()
            invalid[amount_index] = amount
            with self.subTest(subtractive_density=amount), self.assertRaises(ValueError):
                stages.to_unit(invalid)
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

            for source_theta in (self.sliders, stages.DEFAULTS):
                theta = source_theta.copy()
                if theta[stages.NAMES.index("gamut_softness")] == 0.:
                    theta[stages.NAMES.index("gamut_softness")] = .24
                gradient = np.asarray(jax.grad(loss)(theta))
                step = 1.e-5
                expected = [(score(theta + delta) - score(theta - delta)) / (2. * step)
                            for delta in np.eye(len(theta)) * step]
                np.testing.assert_allclose(gradient, expected, atol=6.e-7, rtol=4.e-6)
                if source_theta is self.sliders:
                    active = np.arange(len(theta)) != stages.NAMES.index("gamut_softness")
                    self.assertTrue(np.all(np.abs(gradient[active]) > 1.e-5), gradient)
