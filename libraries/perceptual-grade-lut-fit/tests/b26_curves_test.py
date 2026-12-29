"""Isolated B26 settings replay against the native response functions."""
import json
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import b25_effective_model as a02, b25_model, b26_model
from color_tools.perceptual_grade_lut_fit import alt_black, alt_tone, control_appearance as app, stages
from color_tools.perceptual_grade_lut_fit.b26_curves import curves


class CurvesTest(TestCase):
    def test_identity_and_black_isolation(self):
        base = b25_model.design()
        for d in (a02.DESIGN, base, b26_model.design_from(base, "adaptive-knee")):
            theta = d.reset.copy()
            theta[alt_black.LEVEL] += .2
            data = json.loads(json.dumps(curves(d, theta), allow_nan=False))
            self.assertEqual(set(data), {"q", "tone_x", "tone_y", "gain20", "gain50", "gain100"})
            np.testing.assert_allclose(data["tone_x"], data["tone_y"], atol=1.e-9)
            for key in ("gain20", "gain50", "gain100"):
                np.testing.assert_allclose(data[key], np.ones(len(data["q"])), atol=1.e-12)

    def test_a02_includes_the_native_shoulder(self):
        theta = a02.DESIGN.reset.copy()
        theta[[app.CONTRAST, app.PIVOT, app.STRENGTH, app.KNEE, app.SLOPE]] = 1.5, 1., .6, .2, .15
        data = curves(a02.DESIGN, theta)
        for level in (20, 50, 100):
            row = data[f"gain{level}"]
            self.assertAlmostEqual(row[0], 2. / 1.5)
            i = data["q"].index(.65)
            c = level * stages.chroma_slope.raw_saturation(.65)
            _, saturated, compressed = a02.global_stages(theta, np.array([[level, c, 0.]]))
            self.assertLess(float(compressed[0, 1]), float(saturated[0, 1]))
            self.assertAlmostEqual(row[i], float(compressed[0, 1]) / c)

    def test_tone_and_taper_are_independent(self):
        base = b25_model.design()
        theta = base.reset.copy()
        theta[[app.CONTRAST, app.PIVOT, alt_tone.FIT]] = 1.4, .3, .5
        native = curves(base, theta)
        original = curves(b26_model.design_from(base, "original"), theta)
        for key in native:
            np.testing.assert_allclose(native[key], original[key], atol=1.e-12)
        theta[[b26_model.TAPER, b26_model.THRESHOLD]] = .8, .15
        adaptive = curves(b26_model.design_from(base, "adaptive-knee"), theta)
        self.assertFalse(np.allclose(adaptive["tone_y"], native["tone_y"]))
        self.assertAlmostEqual(adaptive["gain50"][0], native["gain50"][0])
        self.assertLess(adaptive["gain100"][-1], adaptive["gain20"][-1])
        self.assertLess(adaptive["gain20"][-1], native["gain20"][-1])
