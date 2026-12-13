import unittest

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    cube, full, joint, linear, metric, objective, oracle, stages, tone, warp,
)


class FullFitTests(unittest.TestCase):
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

        # Sample smooth, chromatic points over several stops. The separate
        # stage tests exercise the neutral axis, branching surfaces and reset.
        rng = np.random.default_rng(2383)
        scene = np.exp2(rng.uniform(-3, 3, (48, 1))) * rng.uniform(.04, .9, (48, 3))
        target = metric.reference_ucs(np.full_like(scene, .18))
        _, gradient = objective.slider_gradients(theta, scene, target)
        self.assertEqual(tuple(gradient), full.NAMES)
        loss = jax.jit(objective.loss)
        widths = np.r_[linear.UPPER - linear.LOWER, tone.UPPER - tone.LOWER,
                       warp.UPPER - warp.LOWER, stages.UPPER - stages.LOWER]
        for i, (name, step) in enumerate(zip(full.NAMES, widths * 1e-7, strict=True)):
            with self.subTest(slider=name):
                delta = np.zeros_like(theta)
                delta[i] = step
                central = float(loss(theta + delta, scene, target) - loss(theta - delta, scene, target)) / (2 * step)
                np.testing.assert_allclose(gradient[name], central, rtol=1e-3, atol=3e-5)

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
