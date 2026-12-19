import unittest

import jax
import jax.numpy as jnp
import numpy as np
from tests.support import cone_reference as cone, dctl_reference, oracle as host

from color_tools.perceptual_grade_lut_fit import ap1_guard, stages


class StageTests(unittest.TestCase):
    samples = np.array([[0., 0., 0.], [0., 3., -4.], [-7., 1.2, 4.],
                        [10., 0., 0.], [25., -8., 9.], [45., 20., -28.],
                        [85., 3., 75.], [130., 22., 38.], [340., 80., -150.]])
    sliders = np.array([2., -1.5, -4., 7., 9., -3., 12., 7.5,
                        .72, .36, .7, -.55, .55, 1.35, 1.2, .5, .35])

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
        compression = np.array([.62, .71, .8, 1.45, 1.3, 1.7, .75])
        np.testing.assert_allclose(stages.output(self.samples, compression),
                                   stages.reference_output(self.samples, compression),
                                   atol=8e-13, rtol=3e-14)
        np.testing.assert_array_equal(stages.apply(samples, stages.DEFAULTS), samples)

    def test_full_tint_gradient_at_reset_and_saturated_inputs(self):
        points = jnp.array([[0., 0.], [-30., 40.], [300., -50.]])
        heights = jnp.full((len(points),), stages._ANCHORS[2])
        jac = jax.jacfwd(stages._adapt, argnums=2)(heights, points, jnp.zeros(8))
        expected = np.zeros((len(points), 2, 8))
        expected[:, :, 2:4] = np.eye(2)
        np.testing.assert_allclose(jac, expected, atol=1.e-14)

    def test_shoulder_reset_and_high_chroma_across_the_open_range(self):
        samples = np.array([[.37, 7., -6.], [-1048.21, 800., 0.],
                            [0., 1.e18, 0.], [1150., 0., -1.e18]])
        sliders = stages.DEFAULTS.copy()
        for slope in (-.6, 0., .6):
            sliders[-3:] = [0., .95, slope]
            np.testing.assert_array_equal(stages.apply(samples, sliders), samples)
            sliders[-3] = 4.
            result = stages.apply(samples, sliders)
            if not slope:
                np.testing.assert_array_equal(result[:, 0], samples[:, 0])
            np.testing.assert_allclose(result, stages.reference_apply(samples, sliders),
                                       atol=5.e-13, rtol=5.e-14)

    def test_shoulder_gradients_above_cube_white_and_at_shadow_join(self):
        levels = jnp.array([0., 60., 1080., -1200.])
        opponent = jnp.tile(jnp.array([60., -80.]), (4, 1))

        def lightness(slope):
            return stages._shoulder(levels, opponent, (1., 0., slope))[:, 0]

        np.testing.assert_allclose(lightness(-.5), [0., 85., 1105., -1225.])
        for slope in (-.5, 0.):
            np.testing.assert_allclose(jax.jacrev(lightness)(slope), [0., -50., -50., 50.])

    def test_appearance_shoulder_matches_float32_dctl(self):
        levels = np.array([-2., 9., -65., 190., 580., 1050., 1120.])
        radii = 4. + 1.5 * abs(levels)
        wire = cone.pack(levels, .6 * radii, -.8 * radii).astype("f4")
        source = cone.enter(wire)
        samples = np.column_stack((source.ja, source.q[:, 1:]))
        for slope in (-.45, .45):
            controls = dict(chromaCompressionStrength=.85, saturationKnee=.65, compressionSlope=slope)
            sliders = stages.DEFAULTS.copy()
            sliders[-3:] = tuple(controls.values())
            result = stages.apply(samples, sliders)
            expected = cone.pack(*np.asarray(result).T)
            actual = host.run("appearance", wire, controls)
            error = np.max(abs(actual - expected), axis=1)
            np.testing.assert_array_less(error, dctl_reference.tolerance(expected))

    def test_native_parameter_mapping(self):
        dimension = len(stages.NAMES)
        self.assertEqual(dimension, 17)
        for unit in (np.zeros(dimension), np.ones(dimension), stages.to_unit(self.sliders),
                     np.random.default_rng(306).random(dimension)):
            native = np.asarray(stages.from_unit(unit))
            self.assertTrue(np.all(stages.LOWER <= native) and np.all(native <= stages.UPPER))
            np.testing.assert_allclose(stages.from_unit(stages.to_unit(native)), native,
                                       rtol=4e-14, atol=4e-14)
        for name, value in (("adaptance_shadows_a", -100.01),
                            ("saturation_contrast", 4.01), ("tone_crossover_width", np.nan)):
            invalid = stages.DEFAULTS.copy()
            invalid[stages.NAMES.index(name)] = value
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                stages.to_unit(invalid)
        with self.assertRaises(ValueError):
            stages.to_unit(stages.DEFAULTS[:-3])
        for invalid in ([1., .95, -.7], [0., .65, 1.01]):
            with self.assertRaises(ValueError):
                stages.to_unit(np.r_[stages.DEFAULTS[:-3], invalid])
        np.testing.assert_allclose(stages.from_unit(stages.to_unit(stages.DEFAULTS)),
                                   stages.DEFAULTS, atol=2e-14)

    def test_output_native_parameter_mapping(self):
        dimension = len(stages.OUTPUT_NAMES)
        self.assertEqual(dimension, 7)
        self.assertEqual(stages.OUTPUT_NAMES, (
            "output_cyan_threshold", "output_magenta_threshold", "output_yellow_threshold",
            "output_cyan_limit", "output_magenta_limit", "output_yellow_limit", "output_roll_off"))
        np.testing.assert_array_equal(stages.OUTPUT_DEFAULTS, [.8, .8, .8, 1., 1., 1., 1.2])
        settings = np.array([.61, .72, .83, 1.4, 1.2, 1.8, .75])
        for unit in (np.zeros(dimension), np.ones(dimension),
                     stages.output_to_unit(settings),
                     np.random.default_rng(930).random(dimension)):
            native = np.asarray(stages.output_from_unit(unit))
            self.assertTrue(np.all(stages.OUTPUT_LOWER <= native)
                            and np.all(native <= stages.OUTPUT_UPPER))
            np.testing.assert_allclose(stages.output_from_unit(stages.output_to_unit(native)), native,
                                       rtol=4e-14, atol=4e-14)
        for invalid, value in ((0, -0.01), (3, 2.01), (6, 4.01)):
            controls = stages.OUTPUT_DEFAULTS.copy()
            controls[invalid] = value
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                stages.output_to_unit(controls)

    def test_all_native_gradients_against_reference_perturbations(self):
        # The exact neutral has no unique eccentricity tangent. Compare
        # central differences on chromatic rows and check all rows for finiteness.
        samples = self.samples[np.any(self.samples[:, 1:] != 0., axis=1)]
        jac = jax.jacrev(lambda t: jnp.sum(stages.output(stages.apply(self.samples, t))))
        self.assertTrue(np.isfinite(jac(stages.DEFAULTS)).all())
        weights = np.random.default_rng(706).normal(size=samples.shape)

        def loss(theta):
            return jnp.sum(weights * stages.output(stages.apply(samples, theta)))

        def score(theta):
            return np.sum(weights * stages.reference_output(
                stages.reference_apply(samples, theta)))

        for source_theta in (self.sliders, stages.DEFAULTS):
            theta = source_theta.copy()
            gradient = np.asarray(jax.grad(loss)(theta))
            step = 1.e-5
            expected = []
            for index, delta in enumerate(np.eye(len(theta)) * step):
                if theta[index] == stages.LOWER[index]:
                    # Forward difference of second order at the zero-strength endpoint.
                    derivative = (-3. * score(theta) + 4. * score(theta + delta) - score(theta + 2. * delta))
                else:
                    derivative = score(theta + delta) - score(theta - delta)
                expected.append(derivative / (2. * step))
            np.testing.assert_allclose(gradient, expected, atol=6.e-7, rtol=4.e-6)
            if source_theta is self.sliders:
                active = np.abs(expected) > 1.e-5
                self.assertTrue(np.all(np.abs(gradient[active]) > 1.e-5), gradient)

    def test_output_gradients_are_finite_below_threshold_and_match_replay(self):
        weights = np.random.default_rng(851).normal(size=self.samples.shape)
        controls = np.array([.58, .66, .74, 1.5, 1.3, 1.7, .75])

        def loss(theta):
            return jnp.sum(weights * stages.output(self.samples, theta))

        def score(theta):
            return np.sum(weights * stages.reference_output(self.samples, theta))

        gradient = np.asarray(jax.grad(loss)(controls))
        step = 1.e-5
        expected = [(score(controls + delta) - score(controls - delta)) / (2. * step)
                    for delta in np.eye(len(controls)) * step]
        self.assertTrue(np.isfinite(gradient).all(), gradient)
        np.testing.assert_allclose(gradient, expected, atol=8.e-7, rtol=5.e-6)

    def test_minimum_roll_off_has_finite_gradients_at_hard_limits(self):
        ratios = jnp.array([0., .4, .8, 1., 1.25, 2.])

        def mapped(params):
            rgb = jnp.stack((1. - ratios, jnp.ones_like(ratios), jnp.zeros_like(ratios)), axis=-1)
            return 1. - ap1_guard.compress(rgb, *params)[:, 0]

        for params in ([1., 1., .5], [.8, 1., .5], [1., 2., .5]):
            params = jnp.array(params)
            np.testing.assert_array_equal(mapped(params), np.minimum(ratios, 1.))
            np.testing.assert_array_equal(jax.jacrev(mapped)(params), np.zeros((len(ratios), 3)))
