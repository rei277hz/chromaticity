import unittest
from unittest.mock import patch

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    ap1_guard, cube, full, joint,
    linear, metric, objective, oracle, stages, tone, warp,
)


class FullFitTests(unittest.TestCase):
    def test_horizontal_output_defaults_to_ap1(self):
        theta = full.DEFAULTS.copy()
        scene = linear.cineon_to_ap1(cube.coordinates(5))

        expected = full.guarded_ap1(scene, theta)
        reference_expected = full.reference_guarded_ap1(scene, theta)
        np.testing.assert_allclose(expected, reference_expected, atol=5e-7, rtol=2e-7)
        self.assertIs(objective.controls(theta), full)
        np.testing.assert_allclose(objective.shape(theta, scene),
                                   oracle.display_encoded(reference_expected)**2.4,
                                   atol=5e-4)

        with patch.object(full.ap1_guard, "apply",
                          side_effect=AssertionError("hard AP1 projection ran")):
            limited = full.guarded_ap1(scene, theta)
            reference_limited = full.reference_guarded_ap1(scene, theta)
        self.assertTrue(np.all((limited >= -1.e-7) & (limited <= ap1_guard._PEAK + 1.e-7)))
        np.testing.assert_allclose(limited, reference_limited, atol=5e-7, rtol=2e-7)
        self.assertFalse(hasattr(full, "HK_REPAIR"))

        chart_samples = np.array([[0., 0., 0.], [20., 8., -3.], [75., -15., 22.],
                                  [110., 25., 15.], [-4., 3., 5.]])
        np.testing.assert_allclose(ap1_guard.decode(chart_samples),
                                   ap1_guard.reference_decode(chart_samples),
                                   atol=5e-8, rtol=2e-8)

    def test_selectable_horizontal_output_gamut(self):
        theta = full.DEFAULTS.copy()
        scene = np.array([[0.02, 0.04, 1.8], [1.4, 0.03, 0.02],
                          [0.01, 0.9, 0.03], [1.5, 1.1, 0.8]])
        for gamut in ("ap1", "rec2020", "rec709"):
            with self.subTest(gamut=gamut):
                actual = full.guarded_ap1(scene, theta, gamut=gamut)
                expected = full.reference_guarded_ap1(scene, theta, gamut=gamut)
                np.testing.assert_allclose(actual, expected, atol=5e-7, rtol=2e-7)
        np.testing.assert_allclose(full.guarded_ap1(scene, theta, limit_to_gamut=False, gamut="ap1"),
                                   full.guarded_ap1(scene, theta, limit_to_gamut=False, gamut="rec709"),
                                   atol=2e-12, rtol=2e-13)
        self.assertFalse(np.allclose(full.guarded_ap1(scene, theta, gamut="ap1"),
                                     full.guarded_ap1(scene, theta, gamut="rec709"),
                                     atol=1e-5, rtol=1e-6))

    def test_complete_forward_replay_and_native_derivatives(self):
        theta = full.DEFAULTS.copy()
        theta[:full.WARP.start] += [-.4, .005, -.003, .02, -.04, 10., -1., 2., -1.,
                                    2., 5., 180., .1, .45]
        theta[full.WARP.start:full.WARP.stop-1] += np.tile([.1, -1.2, 4., 2., -3.], 6) * np.repeat(
            np.linspace(-1., 1., 6), 5)
        theta[full.EFFECTS] = [1., -.8, .5, -.2, -.4, .9, 1.5, -.75, .3,
                               1.15, .4, -.2, .35, .6, .8]
        theta[full.OUTPUT] = [.68, .74, .82, 1.35, 1.5, 1.28, 1.7]
        self.assertEqual(len(set(full.NAMES)), 67)
        self.assertEqual(full.FIXED_SETTINGS, {
            "saturation_gain": 1., "tone_hk_influence": 1., "input_white_nits": 203.})
        self.assertTrue(set(full.FIXED_SETTINGS).isdisjoint(full.NAMES))
        self.assertEqual(full.NAMES[:full.WARP.start], joint.NAMES)
        np.testing.assert_allclose(full.from_unit(full.to_unit(theta)), theta, atol=1e-10)
        scene = linear.cineon_to_ap1(cube.coordinates(5))
        codes, _ = oracle.replay(theta, scene)
        np.testing.assert_allclose(objective.shape(theta, scene), codes**2.4, atol=5e-4)

        # Sample smooth, chromatic points over several stops. The separate
        # stage tests exercise the neutral axis, branching surfaces and reset.
        rng = np.random.default_rng(2383)
        scene = np.exp2(rng.uniform(-3, 3, (48, 1))) * rng.uniform(.04, .9, (48, 3))
        target = metric.reference_ucs(np.full_like(scene, .18))
        score = jax.jit(objective.loss)
        widths = np.r_[linear.UPPER - linear.LOWER, tone.UPPER - tone.LOWER,
                       warp.UPPER - warp.LOWER, stages.UPPER - stages.LOWER,
                       stages.OUTPUT_UPPER - stages.OUTPUT_LOWER]
        _, gradient = objective.slider_gradients(theta, scene, target)
        self.assertEqual(tuple(gradient), full.NAMES)
        for i, (name, step) in enumerate(zip(full.NAMES, widths * 1e-7, strict=True)):
            with self.subTest(slider=name):
                delta = np.zeros_like(theta)
                delta[i] = step
                central = float(score(theta + delta, scene, target)
                                - score(theta - delta, scene, target)) / (2 * step)
                np.testing.assert_allclose(gradient[name], central, rtol=1e-3, atol=3e-5)

    def test_invalid_settings_rejected_before_eager_shape_and_replay(self):
        scene = np.zeros((1, 3))
        for invalid, value in (("warp_radial_spread_30", -100.),
                               ("output_cyan_threshold", 1.01),
                               ("output_magenta_limit", .99),
                               ("output_roll_off", 4.01)):
            theta = full.DEFAULTS.copy()
            theta[full.NAMES.index(invalid)] = value
            for forward in (objective.shape, oracle.replay):
                with self.subTest(settings=invalid, forward=forward.__name__), self.assertRaises(ValueError):
                    forward(theta, scene)
