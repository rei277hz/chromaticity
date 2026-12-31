"""The neutral ramp, physical Tone edits and signed rays used by the blind review."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    chart, control_toning, ok_jmh, pg012_chart as model, pg012_tone as tone,
)


class ToneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = tone.designs(json.loads(Path(os.environ["MODEL"]).read_text()))

    def test_all_neutral_curves_match_and_each_donor_is_native(self):
        test = tone.audit(self.models)
        self.assertEqual(len(test["curves"]), 40)
        self.assertLess(test["maximum"], 1.e-10)
        pixels = np.r_[np.random.default_rng(6).uniform(-.2, 2., size=(96, 3)), [[0., 0., 0.]]]
        for donor, d in self.models.items():
            for edit in tone.edits():
                for amount in edit["amounts"]:
                    settings = {edit["key"]: amount}
                    curve = tone.prepare(d, settings)
                    native = model.evaluate_ap1(d, pixels, settings)
                    np.testing.assert_allclose(tone.render(pixels, curve, donor, donor), native,
                                               atol=1.e-10, rtol=1.e-10)

    def test_signed_rays_and_reset(self):
        pixels = np.array([[.05, -.01, .3], [0., 0., 0.], [2., .1, 1.], [-.1, -.3, -.01]])
        p = np.array([[0., 0., 0.], [0., 1., 2.], [-3., 1., 5.], [22., 0., 0.], [10., 49., -7.]])
        for donor, d in self.models.items():
            for receiver in tone.CHARTS:
                np.testing.assert_allclose(tone.render(pixels, tone.prepare(d, {}), donor, receiver), pixels,
                                           atol=1.e-10, rtol=1.e-10)
                curve = tone.prepare(d, {"toe_lift_ev": 2.})
                moved = np.asarray(tone.move(p, curve, donor, receiver))
                self.assertTrue(np.all(np.isfinite(moved)))
                np.testing.assert_allclose(np.cross(p, moved), 0., atol=1.e-9)
                np.testing.assert_array_equal(np.sign(p), np.sign(moved))
                expected = np.abs(p[:, 0]) if receiver == "jmh" else control_toning.brightness(p)
                self.assertEqual(float(expected[1]) == 0., receiver == "jmh")

    def test_hk55_neutral_match_and_signed_rays(self):
        audit = tone.audit(self.models, hk=True)
        self.assertEqual(len(audit["curves"]), 40)
        self.assertLess(audit["maximum"], 1.e-10)
        points = np.array([[0., 0., 0.], [0., 3., -4.], [-55., -12., 16.], [10., 49., -7.],
                           [-2., 0., 0.], [22., 0., 0.], [200., 75., -90.], [320., -12., 9.]])

        def height(p):
            return np.sqrt(p[:, 0]**2 + 55. * np.hypot(p[:, 1], p[:, 2]))

        # A color's output height must match that of the neutral at its
        # input height, even for nonzero M at J=0 or beyond the last knot.
        neutral = np.zeros_like(points)
        neutral[:, 0] = height(points)
        for donor, d in self.models.items():
            reset = tone.compensated(points, tone.prepare(d, {}), donor)
            np.testing.assert_allclose(reset, points, atol=1.e-10, rtol=1.e-10)
            for edit in tone.edits():
                curve = tone.prepare(d, {edit["key"]: edit["amounts"][1]})
                moved = np.asarray(tone.compensated(points, curve, donor))
                expected = tone.move(neutral, curve, donor, "jmh")[:, 0]
                np.testing.assert_allclose(height(moved), expected, rtol=1.e-11, atol=1.e-11)
                np.testing.assert_array_equal(np.sign(moved), np.sign(points))
                np.testing.assert_allclose(np.cross(points, moved), 0., atol=1.e-9)
                recovered = tone.compensated(moved, curve, donor, inverse=True)
                np.testing.assert_allclose(recovered, points, atol=1.e-10, rtol=1.e-10)

    def test_colored_pixels_can_differ(self):
        scene = np.array([[.9, .03, .05], [.06, .04, 1.]])
        self.assertTrue(np.isfinite(chart.enter(scene)).all() and np.isfinite(ok_jmh.enter(scene)).all())
        for donor, d in self.models.items():
            curve = tone.prepare(d, {"input_midtones_ev": .75})
            a, b = (np.asarray(tone.render(scene, curve, donor, r)) for r in tone.CHARTS)
            self.assertGreater(np.max(abs(a - b)), .005)
            hk = tone.render(scene, curve, donor, tone.HK_VARIANT)
            self.assertGreater(np.max(abs(a - hk)), .005)
            expected = ok_jmh.leave(tone.compensated(ok_jmh.enter(scene), curve, donor))
            np.testing.assert_allclose(hk, expected, rtol=1.e-10, atol=1.e-10)


if __name__ == "__main__":
    unittest.main()
