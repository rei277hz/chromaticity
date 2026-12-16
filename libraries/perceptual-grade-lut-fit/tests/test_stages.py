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
                        .72, .36, .7, -.55, .55, 1.35, .55, 1.18, .23, 10., 280., .24])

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

    def test_chroma_shoulder_is_continuous_monotone_and_absolute(self):
        theta = stages.DEFAULTS.copy()
        strength = stages.NAMES.index("chroma_compression_strength")
        for ja in (0., 25., -50., 100.):
            knee = .4 * abs(ja)
            chroma = np.array([0., knee / 2., knee, knee + 1.e-6, knee + 10., knee + 100., 1.e6])
            points = np.column_stack((np.full_like(chroma, ja), .8 * chroma, -.6 * chroma))
            outputs = []
            for amount in (0., .5, 2., 4.):
                theta[strength] = amount
                result = np.asarray(stages.output(points, theta, limit_to_gamut=False))
                np.testing.assert_allclose(result, stages.reference_output(points, theta, limit_to_gamut=False),
                                           rtol=1.e-10, atol=3e-11)
                if amount == 0.:
                    np.testing.assert_array_equal(result, points)
                np.testing.assert_array_equal(result[:, 0], points[:, 0])
                np.testing.assert_allclose(result[:, 2], -.75 * result[:, 1], atol=2e-14)
                outputs.append(np.hypot(result[:, 1], result[:, 2]))
            outputs = np.asarray(outputs)
            self.assertTrue(np.all(np.diff(outputs[:, 3:], axis=0) <= 1.e-14))
            self.assertTrue(np.all(np.diff(outputs, axis=1) >= 0.))
            np.testing.assert_allclose(outputs[:, :3], np.tile(chroma[:3], (4, 1)), atol=5e-13)
            np.testing.assert_allclose(outputs[2, -1], knee + 50., atol=.003)

        def channel(amount):
            controls = jnp.asarray(theta).at[strength].set(amount)
            return stages.output(points[-2:-1], controls, limit_to_gamut=False)[0, 1]

        derivative = jax.grad(channel)(0.)
        forward_difference = (channel(1.e-6) - channel(0.)) / 1.e-6
        np.testing.assert_allclose(derivative, forward_difference, rtol=2.e-6, atol=1.e-7)

    def test_slope_preserves_path_and_requires_compression(self):
        samples = np.array([[40., 10., 0.], [40., 16., 0.], [40., 32., 0.], [-40., 32., 0.]])
        settings = stages.DEFAULTS.copy()
        settings[stages.NAMES.index("slope")] = .25
        mapped = np.asarray(stages.output(samples, settings, limit_to_gamut=False))
        np.testing.assert_array_equal(mapped[:2], samples[:2])
        self.assertLess(mapped[2, 0], samples[2, 0])
        np.testing.assert_allclose(abs(mapped[:, 0]) - .25 * mapped[:, 1],
                                   abs(samples[:, 0]) - .25 * samples[:, 1])
        settings[stages.NAMES.index("chroma_compression_strength")] = 0.
        changed = settings.copy()
        changed[stages.NAMES.index("slope")] = -.25
        np.testing.assert_array_equal(stages.apply(samples, settings), stages.apply(samples, changed))
        np.testing.assert_allclose(stages.output(samples, settings), stages.output(samples, changed),
                                   atol=1.e-12, rtol=1.e-12)

    def test_soft_ap1_gamut_mapping_and_slope_gradients(self):
        scene = np.array([[1024., 2., 1.], [1., 1024., 2.], [2., 1., 1024.],
                          [1024., 1024., 0.], [0., 1024., 1024.]])
        physical = np.asarray(chart.enter(scene))
        theta = stages.DEFAULTS.copy()
        theta[stages.NAMES.index("slope")] = .18
        theta[stages.NAMES.index("saturation_knee")] = .3
        theta[stages.NAMES.index("chroma_compression_strength")] = .8
        theta[stages.NAMES.index("gamut_softness")] = .22

        actual = np.asarray(stages.output(physical, theta))
        expected = stages.reference_output(physical, theta)
        np.testing.assert_allclose(actual, expected, atol=3.e-6, rtol=2.e-8)
        rgb = np.asarray(ap1_guard.decode(actual))
        self.assertTrue(np.all((rgb >= -1.e-7) & (rgb <= ap1_guard._PEAK + 1.e-7)))
        unbounded = stages.reference_output(physical, theta, limit_to_gamut=False)
        np.testing.assert_allclose(actual[:, 0], ap1_guard.reference_soft_lightness(unbounded[:, 0], .22),
                                   rtol=2.e-7, atol=2.e-9)

        weights = np.random.default_rng(509).normal(size=physical.shape)

        def value(settings):
            return float(np.sum(weights * stages.reference_output(
                physical, settings)))

        def loss(settings):
            return jnp.sum(weights * stages.output(jnp.asarray(physical), settings))

        gradient = np.asarray(jax.grad(loss)(jnp.asarray(theta)))
        step = 1.e-5
        for name in ("slope", "gamut_softness"):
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
        theta[stages.NAMES.index("chroma_compression_strength")] = 0.
        theta[stages.NAMES.index("slope")] = .3

        open_range = np.asarray(stages.output(physical, theta,
                                              limit_to_gamut=False))
        self.assertLess(np.max(np.abs(open_range - physical)), 1.e-12)
        theta[stages.NAMES.index("slope")] = 0.
        open_range = np.asarray(stages.output(physical, theta,
                                              limit_to_gamut=False))
        np.testing.assert_array_equal(open_range, physical)

        clipped = np.asarray(stages.output(physical, theta, limit_to_gamut=True))
        rgb = np.asarray(ap1_guard.decode(clipped))
        self.assertTrue(np.all((rgb >= -1.e-7) & (rgb <= ap1_guard._PEAK + 1.e-7)))

        theta[stages.NAMES.index("gamut_softness")] = .35
        softened = np.asarray(stages.output(physical, theta, limit_to_gamut=True))
        self.assertGreater(np.max(np.abs(softened - clipped)), 1.e-5)
        np.testing.assert_array_equal(
            stages.output(physical, theta, limit_to_gamut=False), physical)

    def test_ordered_native_parameter_mapping(self):
        dimension = len(stages.NAMES)
        self.assertEqual(stages.DEFAULTS[stages.NAMES.index("slope")], 0.)
        self.assertEqual(stages.DEFAULTS[stages.NAMES.index("saturation_knee")], .4)
        self.assertEqual(stages.DEFAULTS[stages.NAMES.index("chroma_compression_strength")], 2.)
        self.assertEqual(stages.DEFAULTS[stages.NAMES.index("gamut_softness")], 0.)
        slope_index = stages.NAMES.index("slope")
        self.assertEqual(stages.LOWER[slope_index], -1.)
        self.assertEqual(stages.UPPER[slope_index], 1.)
        self.assertEqual(stages.UPPER[stages.NAMES.index("saturation_knee")], 2.)
        self.assertEqual(stages.UPPER[stages.NAMES.index("chroma_compression_strength")], 4.)
        self.assertEqual(stages.LOWER[stages.NAMES.index("gamut_softness")], 0.)
        self.assertEqual(stages.UPPER[stages.NAMES.index("gamut_softness")], .5)
        for unit in (np.zeros(dimension), np.ones(dimension), stages.to_unit(self.sliders),
                     np.random.default_rng(306).random(dimension)):
            native = np.asarray(stages.from_unit(unit))
            self.assertTrue(np.all(stages.LOWER <= native) and np.all(native <= stages.UPPER))
            np.testing.assert_allclose(stages.from_unit(stages.to_unit(native)), native,
                                       rtol=4e-14, atol=4e-14)
        for name, value in (("saturation_knee", -0.01), ("saturation_knee", 2.01),
                            ("chroma_compression_strength", -0.01),
                            ("chroma_compression_strength", 4.01),
                            ("gamut_softness", -.01), ("gamut_softness", .501)):
            invalid = stages.DEFAULTS.copy()
            invalid[stages.NAMES.index(name)] = value
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                stages.to_unit(invalid)
        amount_index = slope_index
        for amount in (-1., 1.):
            native = stages.DEFAULTS.copy()
            native[amount_index] = amount
            np.testing.assert_allclose(stages.from_unit(stages.to_unit(native)), native, atol=2e-14)
        for amount in (-.4501, .4501):
            invalid = stages.DEFAULTS.copy()
            invalid[stages.OUTPUT] = 2.
            invalid[amount_index] = amount
            with self.subTest(slope=amount), self.assertRaises(ValueError):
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

        def loss(theta):
            return jnp.sum(weights * stages.output(stages.apply(self.samples, theta), theta))

        def score(theta):
            return np.sum(weights * stages.reference_output(
                stages.reference_apply(self.samples, theta), theta))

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
                active = np.abs(expected) > 1.e-5
                self.assertTrue(active[stages.NAMES.index("slope")])
                self.assertTrue(np.all(np.abs(gradient[active]) > 1.e-5), gradient)
