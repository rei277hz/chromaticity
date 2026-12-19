"""Current CPU bake and inverse-stack contracts."""
import unittest

import numpy as np

from color_tools.perceptual_grade_reference import (
    BakeStack, LinearSettings, Model, Settings, Stack, Warp6Settings,
)


class ReferenceBakeSupportTests(unittest.TestCase):
    def test_cpu_bake_matches_analytic_forward_for_current_stages(self):
        settings = Settings(
            linear=LinearSettings(exposure=0.2),
            warp=Warp6Settings(exposure_stops=(0.2, -0.1, 0.0, 0.0, 0.1, -0.2)),
            output={"limit_to_gamut": False},
        )
        points = np.array([
            [0.1, 0.2, 0.3], [0.7, 0.2, 0.1], [0.02, 0.08, 0.4], [0.0, 0.0, 0.0],
        ])
        actual = BakeStack([settings]).bake_native(points)
        expected = Model(settings).forward_native(points)
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-13)

    def test_inverse_stack_roundtrips_limited_interior(self):
        settings = Settings(
            warp=Warp6Settings(exposure_stops=(0.1, -0.05, 0.0, 0.05, 0.0, -0.1)),
        )
        points = np.array([[0.2, 0.3, 0.4], [0.4, 0.25, 0.15], [0.25, 0.35, 0.2]])
        forward = Stack([settings]).apply_native(points)
        recovered = Stack([settings], ["INVERSE"]).apply_native(forward)
        np.testing.assert_allclose(recovered, points, rtol=3e-8, atol=8e-10)
        baked = BakeStack([settings], ["INVERSE"]).bake_native(forward)
        np.testing.assert_allclose(baked, points, rtol=3e-8, atol=8e-10)

    def test_gpu_baking_fails_explicitly(self):
        with self.assertRaisesRegex(NotImplementedError, "no GPU baker"):
            BakeStack([Settings()]).bake_native([[0.2, 0.2, 0.2]], backend="GPU")


if __name__ == "__main__":
    unittest.main()
