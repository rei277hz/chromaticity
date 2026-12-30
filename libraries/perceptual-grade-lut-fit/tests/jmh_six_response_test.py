"""Frozen Toe edits preserve the tracked color across ablations and stage changes."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import jmh_six_response as response


class ResponseTests(unittest.TestCase):
    def test_weighted_peak_can_move_away_from_tracked_color(self):
        colors = np.array([[-2., 1., 0.], [-3., 1., .5]])
        values = np.stack((colors, colors + [[2., 0., 0.], [0., 1., 0.]]))
        args = np.array([.1, .9]), np.array([100, 33]), 0
        result = response.energy(values, *args)
        self.assertEqual(result["peak_index"], 33)
        self.assertAlmostEqual(result["fraction"], .4 / 1.3)
        self.assertAlmostEqual(result["peak_fraction"], .9 / 1.3)
        self.assertEqual(result["max_abs"], 2.)
        self.assertEqual(result["chart_max_abs"], 3.)
        self.assertEqual(result["max_change"], 2.)
        static = response.energy(np.stack((colors, colors)), *args)
        self.assertIsNone(static["fraction"])
        self.assertIsNone(static["peak_index"])
        self.assertIsNone(static["peak_fraction"])
        values[1, 0, 2] = np.nan
        with self.assertRaises(ValueError):
            response.energy(values, *args)

    def test_isolated_control_resets(self):
        controls = {f"warp_exposure_stops_{i}": .5 for i in range(6)}
        cases = {name: reset for name, _, reset in response.experiments(controls)}
        self.assertEqual(set(cases["neutral_exposure"]), set(controls))
        self.assertEqual(cases["neutral_linear_exposure"], dict(exposure=0.))
        self.assertEqual(cases["neutral_global"], cases["neutral_stops"] | cases["neutral_contrast"])
        self.assertTrue(all(not cases[k] for k in response.model.TAILS))
        with self.assertRaises(ValueError):
            list(response.experiments({}))

    def test_open_ap1_replay_of_a_signed_probe(self):
        scene = np.array([[-.001, .005, .007], [.04, .03, .05], [.3, .4, .5]])
        weights = np.array([.2, .3, .5])
        controls = {"saturation_stops": .75, "shadow_saturation": .5}
        d = response.model.design(response.model.BASE)
        row = response.measure(d, controls, scene, weights, np.arange(3), 0)
        stages = row["stages"]
        self.assertIsNone(stages["X"]["ap1"]["fraction"])
        self.assertGreater(stages["T"]["jmh"]["total"], 0.)
        self.assertGreater(stages["S"]["ap1"]["max_abs"], stages["N"]["ap1"]["max_abs"])
        expected = response.probe.local(d, controls, {"train": (scene, weights)}, toe=True)["train"]["all"]
        np.testing.assert_allclose(row["independent"], expected["unique"], atol=1.e-7)
        for token in response.ORDER:
            ap1 = np.asarray(stages[token]["ap1"]["values"])
            np.testing.assert_allclose(stages[token]["cones"]["values"], ap1 @ response.ok_jmh._TO_CONES.T)


if __name__ == "__main__":
    unittest.main()
