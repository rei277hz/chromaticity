"""Verify the differentiable Standard preset and independent chart replay."""
from dataclasses import replace
import os
from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import b26_host, b26_opendrt, linear, metric, xyz


HOST = os.environ["OPENDRT_HOST"]
SAMPLES = np.array([
    [0.] * 3, [.18] * 3, [1.] * 3, [16.] * 3, [1024.] * 3,
    [1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., 0., 1.],
    [-.1, .2, .6], [.125, -.5, .5], [-1., -2., -.5], [0., -.2, 8.],
    [1000., 30., 0.], [20., 1024., 1025.], [1.e-8, .001, 0.],
])


class OpenDRTTests(TestCase):
    def test_official_host_and_chart(self):
        source = xyz.load_chart(os.environ["CHART"])
        self.assertEqual(source.size, 256)
        rgb = np.vstack((SAMPLES, source.pixels @ linear.XYZ_D65_TO_AP1.T))
        expected = b26_host.display_linear(HOST, rgb)
        actual = np.asarray(jax.jit(b26_opendrt.display_linear)(rgb))
        self.assertTrue(np.all((actual >= 0.) & (actual <= 1.)))
        np.testing.assert_allclose(actual, expected, atol=4.e-5, rtol=2.e-5)
        signed = np.array([[-.1, .2, .6]])
        self.assertFalse(np.allclose(b26_opendrt.display_linear(signed),
                                     b26_opendrt.display_linear(np.maximum(signed, 0.))))

    def test_finite_gradients_and_central_differences(self):
        def display(pixel):
            return b26_opendrt.display_linear(pixel[None, :])[0]

        colors = jnp.array([[.29, .17, .33], [.45, .32, .21], [.07, .13, .11], [1.2, 1.4, .8]])
        h = 1.e-6
        fd = np.stack([(b26_opendrt.display_linear(colors + dx) - b26_opendrt.display_linear(colors - dx))
                       / (2. * h) for dx in np.eye(3) * h], axis=-1)
        for jacobian in (jax.jacfwd, jax.jacrev):
            derivatives = jax.jit(jax.vmap(jacobian(display)))
            self.assertTrue(np.isfinite(derivatives(SAMPLES)).all())
            np.testing.assert_allclose(derivatives(colors), fd, atol=2.e-7, rtol=2.e-5)

    def test_host_replay_uses_target_mask_both_weightings_and_correct_splits(self):
        rgb = SAMPLES[:6]
        source = xyz.Chart(rgb @ linear.AP1_TO_XYZ_D65.T, np.zeros(6, np.uint8),
                           np.array([False] * 3 + [True] * 3), ("all",), 256, "fixture")
        target = np.repeat(np.array([.02, .25, 2., .37, .82, 2.])[:, None], 3, axis=1)
        target = target @ linear.REC709_TO_XYZ_D65.T
        mass = np.array([.3, .7, 0., .9, .1, 0.])
        diff = np.asarray(metric.ucs(b26_opendrt.display_linear(rgb))) - xyz.reference_ucs(target)
        error = np.sum(diff ** 2, axis=1)
        scores = {}
        for name, mask in zip(("fit", "holdout", "validation"), (*source.halves(), mass > 0.), strict=True):
            scores[name] = np.average(error[mask], weights=mass[mask])
            scores["uniform_" + name] = error[mask & (mass > 0.)].mean()
        for size, names in ((256, {"fit", "holdout"}), (512, {"validation"})):
            chart = replace(source, size=size)
            measured = b26_host.verify(HOST, rgb, target, chart, mass, scores)
            self.assertEqual(set(measured), names | {"uniform_" + k for k in names})
            for name, check in measured.items():
                self.assertLessEqual(check["relative_error"], .001)
                with self.assertRaisesRegex(ValueError, name):
                    b26_host.verify(HOST, rgb, target, chart, mass, {**scores, name: scores[name] * 1.01})
