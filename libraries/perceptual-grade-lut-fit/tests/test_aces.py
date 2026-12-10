import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit.aces import display_linear
from color_tools.perceptual_grade_lut_fit.oracle import display_encoded


class TestAcesView(unittest.TestCase):
    def test_matches_ocio_display_light(self):
        # Includes the AP1 range operation, tone shoulder, primary corners,
        # dark and bright neutrals, and samples on either side of hue wraps.
        samples = np.array([
            [0, 0, 0], [1e-8] * 3, [.18] * 3, [1] * 3, [16] * 3,
            [1, 0, 0], [0, 1, 0], [0, 0, 1],
            [2, .5, .25], [-.1, .2, .3], [.125, -.5, .5],
            [1500, 30, 0], [20, 1024, 1025], [-1, -2, -.5],
        ])
        rng = np.random.default_rng(3026)
        samples = np.vstack((samples, rng.uniform(-.1, 3., (300, 3))))
        encoded = display_encoded(samples)
        expected = np.sign(encoded) * np.abs(encoded) ** 2.4
        value = np.asarray(display_linear(jnp.asarray(samples)))
        np.testing.assert_allclose(value, expected, atol=4e-5, rtol=2e-5)

    def test_autodiff(self):
        f = lambda x: jnp.sum(display_linear(x) * jnp.array([.2, .7, .1]))
        sample = np.array([.29, .17, .33])
        grad = np.asarray(jax.grad(f)(jnp.asarray(sample)))
        h = 2e-5
        fd = [(float(f(sample + step)) - float(f(sample - step))) / (2 * h)
              for step in np.eye(3) * h]
        np.testing.assert_allclose(grad, fd, atol=2e-7, rtol=2e-5)
        for sample in [[0., 0., 0.], [-1., -2., 0.], [.18, .18, .18], [1024., 4., 1.]]:
            self.assertTrue(np.isfinite(np.asarray(jax.grad(f)(jnp.array(sample)))).all())
