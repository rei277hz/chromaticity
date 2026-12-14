import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import chart


class GradeChartTests(unittest.TestCase):
    def test_signed_opened_and_closed_chart(self):
        rgb = np.array([[0., 0., 0.], [.18, .18, .18], [-.5, -.5, -.5],
                        [-.003, .01, .19], [2., -.1, .07], [1024., 0., 1.],
                        [-3e5, 1e6, 6e5], [2e8, 3e6, -1.1e8]])
        ref_opened = chart.reference_enter(rgb)
        opened = chart.enter(rgb)
        np.testing.assert_allclose(opened, ref_opened, rtol=5e-12, atol=5e-11)
        np.testing.assert_allclose(chart.close(opened), chart.reference_close(ref_opened),
                                   rtol=3e-11, atol=2e-10)
        np.testing.assert_array_equal(np.asarray(opened)[:3, 1:], np.zeros((3, 2)))
        self.assertGreater(np.max(np.abs(chart.response_from_chart(opened))), 400.)

    def test_chart_jacobians(self):
        for fn, ref, x in [(chart.enter, chart.reference_enter, [.47, -.12, .25]),
                           (chart.close, chart.reference_close, [8000., 1500., -600.])]:
            x = np.array(x)
            # The mixed-sign RGB sample puts one cone close to its zero
            # crossing, where the derivative of the .42 power changes rapidly.
            h = 2e-7 * (1. + np.abs(x))
            expected = np.stack([(ref(x + d) - ref(x - d)) / (2. * step)
                                 for d, step in zip(np.diag(h), h)], axis=-1)
            np.testing.assert_allclose(jax.jacrev(fn)(x), expected, rtol=2e-6, atol=6e-7)
        for fn in [chart.enter, chart.close]:
            jacobian = jax.jacrev(fn)(jnp.zeros(3))
            self.assertTrue(np.isfinite(np.asarray(jacobian)).all())

    def test_chart_has_no_hk_export_repair(self):
        self.assertFalse(hasattr(chart, "hk_guard"))
        self.assertFalse(hasattr(chart, "reference_hk_guard"))
