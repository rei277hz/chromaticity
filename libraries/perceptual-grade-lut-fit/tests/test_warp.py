import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import warp
from color_tools.perceptual_grade_reference.warp6 import Warp6, Warp6Settings


class WarpTests(unittest.TestCase):
    # Include hue interpolation across the last-to-first seam, exact anchors,
    # neutrals and both signs of achromatic lightness.
    angles = np.deg2rad(np.r_[np.arange(0., 360., 10.), 359.9999, .0001])
    radius = np.linspace(2., 31., len(angles))
    samples = np.vstack((np.column_stack((np.linspace(-52., 25., len(angles)),
                                          radius * np.cos(angles), radius * np.sin(angles))),
                         [[0., 2., -4.], [40., 0., 0.], [0., 0., 0.], [-20., 0., 0.]]))

    def test_all_sectors_and_slider_order(self):
        fields = ([.2, -.3, .15, -.1, .4, -.45], [-15., 3., 30., -9., 25., -6.],
                  [4., -2., -3., 2., -4., 6.], [18., -8., 3., -17., 42., -2.],
                  [-3., 6., -5., 4., -3., 2.])
        sliders = np.r_[np.array(fields).T.ravel(), .42]
        model = Warp6(Warp6Settings(
            exposure_stops=fields[0], radial_spread=fields[1], radial_hue_offset=fields[2],
            perpendicular_spread=fields[3], perpendicular_hue_offset=fields[4],
            half_influence_saturation=.42))
        self.assertTrue(warp.certified(sliders))
        np.testing.assert_allclose(warp.reference_apply(self.samples, sliders), model.forward(self.samples))
        np.testing.assert_allclose(warp.apply(self.samples, sliders), model.forward(self.samples),
                                   atol=3e-14, rtol=2e-14)
        np.testing.assert_array_equal(warp.apply(self.samples, warp.DEFAULTS), self.samples)

    def test_exposure_uses_signed_height_and_source_chroma(self):
        sliders = warp.DEFAULTS.copy()
        sliders[5:7] = [.5, 100.]  # Exposure and Radial Spread at 90°.
        points = np.array([[40., 0., 20.], [-40., 0., 20.], [0., 0., 9.], [40., 0., 0.]])
        expected = points * [1., 1., 2.] * np.exp2([.4, .4, .5, 0.])[:, None]
        np.testing.assert_allclose(warp.apply(points, sliders), expected, atol=2e-14)

    def test_exposure_interpolation_at_seam_and_neutral(self):
        sliders = warp.DEFAULTS.copy()
        sliders[0] = .5
        sliders[25] = .25
        # At 0°, the 330° and 30° controls average to .375 stops.
        samples = np.array([[10., 7., 0.], [-10., 7., 0.], [0., 7., 0.], [10., 0., 0.]])
        weight = .49 / (.49 + .25**2)
        expected = samples * np.exp2(.375 * np.array([weight, weight, 1., 0.]))[:, None]
        np.testing.assert_allclose(warp.apply(samples, sliders), expected, atol=2e-14)
        sliders[0] = -.25
        np.testing.assert_array_equal(warp.apply(samples, sliders), samples)

    def test_product_certificate(self):
        sliders = warp.DEFAULTS.copy()
        sliders[:-1].reshape(6, 5)[:] = [.5, 150., 90., 150., 90.]
        self.assertTrue(warp.certified(sliders))
        np.testing.assert_allclose(warp.apply(self.samples, sliders),
                                   warp.reference_apply(self.samples, sliders), atol=1e-12)
        for index, value in [(1, -100.), (1, 150.1), (3, -95.1), (3, 150.1),
                             (0, .501), (2, 180.1), (4, 90.1), (30, np.nan)]:
            invalid = warp.DEFAULTS.copy()
            invalid[index] = value
            self.assertFalse(warp.certified(invalid))
            with self.assertRaises(ValueError):
                warp.reference_apply(self.samples, invalid)
        fold = warp.DEFAULTS.copy()
        fold[[2, 4]] = -57.  # Ordered end rays, folded sector interior.
        self.assertFalse(warp.certified(fold))
        self.assertFalse(warp.certified(warp.DEFAULTS[:-1]))

    def test_native_partials_and_reset_derivatives(self):
        rng = np.random.default_rng(7581)
        weights = rng.normal(size=self.samples.shape)
        grad = jax.jit(jax.grad(lambda p: jnp.sum(warp.apply(self.samples, p) * weights)))
        active = warp.DEFAULTS.copy()
        active[:-1] = np.tile([.18, .5, 22., 5., -9.], 6)
        step = (warp.UPPER - warp.LOWER) * 2e-6
        for sliders in (warp.DEFAULTS, active):
            actual = np.asarray(grad(sliders))
            expected = []
            for index, offset in enumerate(np.diag(step)):
                up = warp.reference_apply(self.samples, sliders + offset)
                down = warp.reference_apply(self.samples, sliders - offset)
                expected.append(np.sum((up - down) * weights) / (2. * step[index]))
            np.testing.assert_allclose(actual, expected, atol=3e-8, rtol=2e-6)
            anchors = actual[:-1].reshape(6, 5)
            self.assertTrue(np.all(np.abs(anchors) > 1e-6))
        self.assertEqual(grad(warp.DEFAULTS)[-1], 0.)  # Zero exposure deactivates its pivot.
        self.assertGreater(abs(grad(active)[-1]), 1e-5)
        chart_grad = jax.grad(lambda p: jnp.sum(warp.apply(p, active)))(self.samples)
        self.assertTrue(np.isfinite(chart_grad).all())
