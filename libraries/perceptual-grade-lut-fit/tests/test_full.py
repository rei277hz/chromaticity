import unittest
from unittest.mock import patch

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    ap1_guard, cube, full, full_density_after, full_density_before, full_density_before_gradual, joint,
    linear, metric, objective, oracle, stages, tone, warp,
)


class FullFitTests(unittest.TestCase):
    def test_density_variants_keep_compression_and_skip_both_output_guards(self):
        theta = full.DEFAULTS.copy()
        theta[full.NAMES.index("subtractive_density")] = .7
        scene = linear.cineon_to_ap1(cube.coordinates(5))

        for model, variant, density_before, density_gradual in (
                (full_density_after, "full-density-after", False, False),
                (full_density_before, "full-density-before", True, False),
                (full_density_before_gradual, "full-density-before-gradual", True, True)):
            expected = full.guarded_ap1(
                scene, theta, density_before=density_before, density_gradual=density_gradual,
                hk_repair=False, ap1_limit=False)
            reference_expected = full.reference_guarded_ap1(
                scene, theta, density_before=density_before, density_gradual=density_gradual,
                hk_repair=False, ap1_limit=False)
            np.testing.assert_allclose(expected, reference_expected, atol=5e-7, rtol=2e-7)
            self.assertIs(objective.controls(theta, variant), model)
            np.testing.assert_allclose(objective.shape_for(variant)(theta, scene),
                                       oracle.display_encoded(reference_expected)**2.4,
                                       atol=5e-4)

            with (patch.object(full.chart, "hk_guard", side_effect=AssertionError("H–K repair ran")),
                  patch.object(full.ap1_guard, "apply", side_effect=AssertionError("AP1 projection ran")),
                  patch.object(full.stages, "output", wraps=full.stages.output) as compression):
                actual = model.guarded_ap1(scene, theta)
                np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=3e-14)
                compression.assert_called_once()

            with (patch.object(full.chart, "reference_hk_guard",
                               side_effect=AssertionError("reference H–K repair ran")),
                  patch.object(full.ap1_guard, "reference_apply",
                               side_effect=AssertionError("reference AP1 projection ran")),
                  patch.object(full.stages, "reference_output",
                               wraps=full.stages.reference_output) as reference_compression):
                actual_reference = model.reference_guarded_ap1(scene, theta)
                np.testing.assert_allclose(actual_reference, reference_expected,
                                           atol=2e-13, rtol=3e-14)
                reference_compression.assert_called_once()

        self.assertTrue(full.HK_REPAIR)
        self.assertTrue(full.AP1_LIMIT)
        with (patch.object(full.chart, "hk_guard", wraps=full.chart.hk_guard) as hk_repair,
              patch.object(full.ap1_guard, "apply", wraps=full.ap1_guard.apply) as ap1_limit):
            full.guarded_ap1(scene, theta)
            hk_repair.assert_called_once()
            ap1_limit.assert_called_once()

        with (patch.object(full.chart, "reference_hk_guard",
                           wraps=full.chart.reference_hk_guard) as reference_hk_repair,
              patch.object(full.ap1_guard, "reference_apply",
                           wraps=full.ap1_guard.reference_apply) as reference_ap1_limit):
            full.reference_guarded_ap1(scene, theta)
            reference_hk_repair.assert_called_once()
            reference_ap1_limit.assert_called_once()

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
                               1.15, .4, -.2, .35, .6, .8, .09, .55, .12, .9]
        self.assertEqual(len(set(full.NAMES)), 64)
        self.assertEqual(full.FIXED_SETTINGS, {
            "saturation_gain": 1., "tone_hk_influence": 1., "input_white_nits": 203.})
        self.assertTrue(set(full.FIXED_SETTINGS).isdisjoint(full.NAMES))
        self.assertEqual(full.NAMES[:full.WARP.start], joint.NAMES)
        np.testing.assert_allclose(full.from_unit(full.to_unit(theta)), theta, atol=1e-10)
        scene = linear.cineon_to_ap1(cube.coordinates(5))
        codes, _ = oracle.replay(theta, scene)
        np.testing.assert_allclose(objective.shape(theta, scene), codes**2.4, atol=5e-4)
        before_codes, _ = oracle.replay(theta, scene, variant="full-density-before")
        before_shape = jax.jit(objective.shape_for("full-density-before"))(theta, scene)
        np.testing.assert_allclose(before_shape, before_codes**2.4, atol=5e-4)
        after_codes, _ = oracle.replay(theta, scene, variant="full-density-after")
        after_shape = jax.jit(objective.shape_for("full-density-after"))(theta, scene)
        np.testing.assert_allclose(after_shape, after_codes**2.4, atol=5e-4)
        gradual_codes, _ = oracle.replay(theta, scene, variant="full-density-before-gradual")
        gradual_shape = jax.jit(objective.shape_for("full-density-before-gradual"))(theta, scene)
        np.testing.assert_allclose(gradual_shape, gradual_codes**2.4, atol=5e-4)
        self.assertIsNot(full_density_before, full)
        self.assertIsNot(full_density_after, full)
        self.assertIsNot(full_density_before_gradual, full)
        self.assertEqual(full_density_before.NAMES, full.NAMES)

        # Sample smooth, chromatic points over several stops. The separate
        # stage tests exercise the neutral axis, branching surfaces and reset.
        rng = np.random.default_rng(2383)
        scene = np.exp2(rng.uniform(-3, 3, (48, 1))) * rng.uniform(.04, .9, (48, 3))
        target = metric.reference_ucs(np.full_like(scene, .18))
        after_loss = jax.jit(objective.loss_for("full-density-after"))
        before_loss = jax.jit(objective.loss_for("full-density-before"))
        gradual_loss = jax.jit(objective.loss_for("full-density-before-gradual"))
        widths = np.r_[linear.UPPER - linear.LOWER, tone.UPPER - tone.LOWER,
                       warp.UPPER - warp.LOWER, stages.UPPER - stages.LOWER]
        for variant, score in (("after", after_loss), ("before", before_loss),
                               ("before-gradual", gradual_loss)):
            _, variant_gradient = objective.slider_gradients(
                theta, scene, target, variant=f"full-density-{variant}")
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
        for invalid in ("warp", "knee"):
            theta = full.DEFAULTS.copy()
            if invalid == "warp":
                theta[full.NAMES.index("warp_radial_spread_30")] = -100.
            else:
                theta[-2] = theta[-1]
            for forward in (objective.shape, oracle.replay):
                with self.subTest(settings=invalid, forward=forward.__name__), self.assertRaises(ValueError):
                    forward(theta, scene)
