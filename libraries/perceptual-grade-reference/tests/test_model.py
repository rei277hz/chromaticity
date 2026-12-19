"""Public contracts for the current independent reference model."""
import unittest

import numpy as np

from color_tools.perceptual_grade_reference import (
    LinearSettings, Model, OutputSettings, Settings, ToneStageSettings, Warp6Settings,
)


class ModelTests(unittest.TestCase):
    def test_default_settings_and_nested_stage_mappings(self):
        defaults = Settings()
        self.assertTrue(defaults.output.limit_to_gamut)
        self.assertEqual(defaults.output.gamut, "ap1")
        self.assertEqual(defaults.warp, Warp6Settings())

        settings = Settings(
            linear={"exposure": 0.25},
            warp={"exposure_stops": (0.25,) * 6},
            tone={"input_nits": (1.0, 20.0, 500.0)},
            output={"gamut": "rec2020", "cyan_threshold": .4,
                    "magenta_limit": 1.5, "roll_off": 1.2},
        )
        self.assertIsInstance(settings.linear, LinearSettings)
        self.assertIsInstance(settings.warp, Warp6Settings)
        self.assertIsInstance(settings.tone, ToneStageSettings)
        self.assertIsInstance(settings.output, OutputSettings)
        self.assertEqual(settings.output.gamut, "rec2020")

    def test_reset_model_preserves_in_gamut_native_values(self):
        values = np.array([
            [0.0, 0.0, 0.0],
            [0.18, 0.18, 0.18],
            [0.6, 0.25, 0.1],
        ])
        model = Model()
        np.testing.assert_allclose(model.forward_native(values), values, rtol=2e-12, atol=2e-14)
        self.assertEqual(model.forward_native(np.empty((0, 3))).shape, (0, 3))

    def test_linear_exposure_is_applied_before_nonlinear_stages(self):
        values = np.array([[0.08, 0.11, 0.16], [0.2, 0.18, 0.12]])
        exposed = Model(Settings(linear=LinearSettings(exposure=1.0)))
        reset = Model()
        # The full pipeline includes the gamut limiter, so compare both paths
        # on values that remain in the selected cube after a one-stop gain.
        np.testing.assert_allclose(
            exposed.forward_native(values), reset.forward_native(values * 2.0),
            rtol=3e-12, atol=3e-13,
        )

    def test_unknown_gamut_and_settings_are_rejected(self):
        for settings in ({"output": {"gamut": "p3"}}, {"unknown_setting": {}}):
            with self.subTest(settings=settings), self.assertRaises((TypeError, ValueError)):
                Settings(**settings)


if __name__ == "__main__":
    unittest.main()
