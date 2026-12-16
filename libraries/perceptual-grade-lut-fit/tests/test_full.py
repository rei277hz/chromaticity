import unittest
from unittest.mock import patch

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    ap1_guard, cube, full, full_appearance, full_appearance_exponential, joint,
    linear, metric, objective, oracle, stages, tone, warp,
)


class FullFitTests(unittest.TestCase):
    def test_output_variants_apply_soft_ap1_mapping(self):
        theta = full.DEFAULTS.copy()
        theta[full.NAMES.index("subtractive_density")] = .25
        scene = linear.cineon_to_ap1(cube.coordinates(5))

        for model, variant, saturation_curve in (
                (full_appearance, "full-appearance-rational", "rational"),
                (full_appearance_exponential, "full-appearance-exponential", "exponential")):
            expected = full.guarded_ap1(scene, theta, saturation_curve=saturation_curve)
            reference_expected = full.reference_guarded_ap1(scene, theta,
                                                            saturation_curve=saturation_curve)
            np.testing.assert_allclose(expected, reference_expected, atol=5e-7, rtol=2e-7)
            self.assertIs(objective.controls(theta, variant), model)
            np.testing.assert_allclose(objective.shape_for(variant)(theta, scene),
                                       oracle.display_encoded(reference_expected)**2.4,
                                       atol=5e-4)

            with (patch.object(full.ap1_guard, "soft_map", wraps=full.ap1_guard.soft_map) as mapping,
                  patch.object(full.stages, "output", wraps=full.stages.output) as compression):
                actual = model.guarded_ap1(scene, theta)
                np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=3e-14)
                compression.assert_called_once()
                self.assertGreater(mapping.call_count, 0)

            with (patch.object(full.ap1_guard, "reference_soft_map",
                               wraps=full.ap1_guard.reference_soft_map) as reference_mapping,
                  patch.object(full.stages, "reference_output",
                               wraps=full.stages.reference_output) as reference_compression):
                actual_reference = model.reference_guarded_ap1(scene, theta)
                np.testing.assert_allclose(actual_reference, reference_expected,
                                           atol=2e-13, rtol=3e-14)
                reference_compression.assert_called_once()
                self.assertGreater(reference_mapping.call_count, 0)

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

    def test_complete_forward_replay_and_native_derivatives(self):
        theta = full.DEFAULTS.copy()
        theta[:full.WARP.start] += [-.4, .005, -.003, .02, -.04, 10., -1., 2., -1.,
                                    2., 5., 180., .1, .45]
        theta[full.WARP.start:full.WARP.stop-1] = np.tile([.1, -1.2, 4., 2., -3.], 6) * np.repeat(
            np.linspace(-1., 1., 6), 5)
        theta[full.EFFECTS] = [1., -.8, .5, -.2, -.4, .9, 1.5, -.75, .3,
                               1.15, .4, -.2, .35, .6, .8, .09, .55, .9, .24]
        self.assertEqual(len(set(full.NAMES)), 64)
        self.assertEqual(full.FIXED_SETTINGS, {
            "saturation_gain": 1., "tone_hk_influence": 1., "input_white_nits": 203.})
        self.assertTrue(set(full.FIXED_SETTINGS).isdisjoint(full.NAMES))
        self.assertEqual(full.NAMES[:full.WARP.start], joint.NAMES)
        np.testing.assert_allclose(full.from_unit(full.to_unit(theta)), theta, atol=1e-10)
        scene = linear.cineon_to_ap1(cube.coordinates(5))
        codes, _ = oracle.replay(theta, scene)
        np.testing.assert_allclose(objective.shape(theta, scene), codes**2.4, atol=5e-4)
        variants = (
            (full_appearance, "full-appearance-rational"),
            (full_appearance_exponential, "full-appearance-exponential"),
        )
        for model, variant in variants:
            codes, _ = oracle.replay(theta, scene, variant=variant)
            shape = jax.jit(objective.shape_for(variant))(theta, scene)
            np.testing.assert_allclose(shape, codes**2.4, atol=5e-4)
            self.assertIsNot(model, full)
            self.assertEqual(model.NAMES, full.NAMES)

        # Sample smooth, chromatic points over several stops. The separate
        # stage tests exercise the neutral axis, branching surfaces and reset.
        rng = np.random.default_rng(2383)
        scene = np.exp2(rng.uniform(-3, 3, (48, 1))) * rng.uniform(.04, .9, (48, 3))
        target = metric.reference_ucs(np.full_like(scene, .18))
        scores = {
            variant: jax.jit(objective.loss_for(variant))
            for _, variant in variants
        }
        widths = np.r_[linear.UPPER - linear.LOWER, tone.UPPER - tone.LOWER,
                       warp.UPPER - warp.LOWER, stages.UPPER - stages.LOWER]
        for _, variant in variants:
            score = scores[variant]
            _, variant_gradient = objective.slider_gradients(
                theta, scene, target, variant=variant)
            self.assertEqual(tuple(variant_gradient), full.NAMES)
            for i, (name, step) in enumerate(zip(full.NAMES, widths * 1e-7, strict=True)):
                with self.subTest(variant=variant, slider=name):
                    delta = np.zeros_like(theta)
                    delta[i] = step
                    central = float(score(theta + delta, scene, target)
                                    - score(theta - delta, scene, target)) / (2 * step)
                    np.testing.assert_allclose(variant_gradient[name], central, rtol=1e-3, atol=3e-5)

    def test_invalid_settings_rejected_before_eager_shape_and_replay(self):
        scene = np.zeros((1, 3))
        for invalid in ("warp", "gamut softness"):
            theta = full.DEFAULTS.copy()
            if invalid == "warp":
                theta[full.NAMES.index("warp_radial_spread_30")] = -100.
            else:
                theta[-1] = 4.01
            for forward in (objective.shape, oracle.replay):
                with self.subTest(settings=invalid, forward=forward.__name__), self.assertRaises(ValueError):
                    forward(theta, scene)
