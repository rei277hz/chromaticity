"""Independent inverse accuracy and deterministic selection contracts."""
import unittest

import numpy as np

from color_tools.perceptual_grade_reference import Model, Settings, Warp6Settings
from color_tools.perceptual_grade_reference.inverse import TOLERANCE, choose


class InverseTests(unittest.TestCase):
    def test_reset_inverse_roundtrips_interior_and_empty_batches(self):
        model = Model()
        source = np.array([[0.18, 0.18, 0.18], [0.2, 0.3, 0.4], [0.7, 0.1, 0.2]])
        target = model.forward(source)
        result = model.inverse(target)
        self.assertTrue((result.status == "root").all(), result.status)
        self.assertTrue(np.all(result.residual <= TOLERANCE))
        np.testing.assert_allclose(model.forward(result.value), target, rtol=2e-8, atol=5e-10)
        self.assertEqual(model.inverse(np.empty((0, 3))).value.shape, (0, 3))

    def test_warped_inverse_roundtrips_limited_interior(self):
        settings = Settings(warp=Warp6Settings(
            exposure_stops=(0.1, -0.05, 0.0, 0.05, 0.0, -0.1),
            exposure_bend=(0.35, 0.4, 0.5, 0.65, 0.8, 1.0),
        ))
        model = Model(settings)
        source = np.array([[0.2, 0.3, 0.4], [0.4, 0.25, 0.15]])
        target = model.forward(source)
        result = model.inverse(target)
        self.assertTrue((result.status == "root").all(), result.status)
        np.testing.assert_allclose(model.forward(result.value), target, rtol=2e-8, atol=5e-10)

    def test_candidate_choice_prefers_nearest_root_and_lowest_error_fallback(self):
        values = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
        value, error, status = choose(values, [TOLERANCE / 2, TOLERANCE / 3], [2.7, 2.0, 1.0])
        np.testing.assert_array_equal(value, values[1])
        self.assertLess(error, TOLERANCE)
        self.assertEqual(status, "root")

        value, error, status = choose(values, [1e-3, 2e-3], [2.7, 2.0, 1.0])
        np.testing.assert_array_equal(value, values[0])
        self.assertEqual(error, 1e-3)
        self.assertEqual(status, "approximate")


if __name__ == "__main__":
    unittest.main()
