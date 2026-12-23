"""Deployed Tone table, derivative and signed full-grade recovery."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import balance_lookup as lookup


class BalanceLookupTest(unittest.TestCase):
    def test_cost(self):
        d = lookup.model.Design()
        target = lookup.laws.knots(d.locations)[0]
        table = lookup.tables.build(d.reset, target, 256, dtype=np.float32)
        profiles = {}
        for runtime in (lookup.INVERSE, lookup.PAIRED):
            self.assertTrue(runtime.noniterative(d, table))
            profiles[runtime] = runtime.cost(d, table)
        for device in ("cpu", "gpu"):
            self.assertLess(profiles[lookup.PAIRED]["open"][device], profiles[lookup.INVERSE]["open"][device])
            self.assertLess(profiles[lookup.PAIRED]["inverse"][device], profiles[lookup.INVERSE]["inverse"][device])

    def test_select_and_replay(self):
        from color_tools.perceptual_grade_lut_fit import control_appearance, control_landmarks
        d = lookup.model.Design(hue="linear")
        theta = d.reset.copy()
        theta[9:12] = [1., 32., 1200.]
        theta[control_landmarks.FIT] = 0.
        theta[control_landmarks.SHADOW] = 1.
        theta[control_appearance.FOLLOW] = .7
        scene = np.array([[0., 0., 0.], [.18, .18, .18], [.5, .2, .8],
                          [-.1, .2, .6], [1.1, 0., 10.], [-.2, -.2, -.2]])
        keep = np.ones(len(scene), bool)
        weights = {"photo": keep, "uniform": keep}
        entries = {"sample": ({"mode": "xyz"}, None, keep, weights)}
        settings = {("sample", "photo"): theta, ("sample", "uniform"): d.reset}
        deployed = lookup.select(d, settings, entries, scene, dense=False, sizes=(256, 4096))
        for runtime, result in deployed.items():
            self.assertTrue(result.profile["passed"], result.profile)
            self.assertEqual(result.profile["tested_cells"][0], 256)
            for key, checks in result.screens.items():
                self.assertTrue(checks["lookup"]["passed"], checks)
                self.assertEqual(checks["lookup"]["audit"]["cells"], result.profile["cells"])
                self.assertEqual(checks["hue_density"]["max_slope_jump"], 0.)
                self.assertEqual(result.profile["reads"]["inverse"], 6)
                if runtime.paired:
                    actual = lookup._render(settings[key], scene, result.packed[key], mode="xyz", design=d)
                    expected = lookup.model.render(settings[key], scene, mode="xyz", design=d)[1]
                    np.testing.assert_allclose(actual, expected, rtol=2.e-4, atol=1.e-3)
