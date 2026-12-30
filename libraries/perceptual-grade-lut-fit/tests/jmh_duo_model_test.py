"""Automatic shadows must retain signed inversion, neutral reset and ordered knots."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import jmh_control_study as study
from color_tools.perceptual_grade_lut_fit import jmh_duo_fit_data as fit_data
from color_tools.perceptual_grade_lut_fit import jmh_duo_model as model
from color_tools.perceptual_grade_lut_fit import jmh_shadow as sh


class ShadowTests(unittest.TestCase):
    def test_exact_reset_and_physical_agreement(self):
        for key in model.IDS:
            d = model.design(key)
            self.assertNotIn("shadow_contrast", d.names_for("xyz"))
            self.assertEqual(len(model.design("current").names_for("xyz")) - len(d.names_for("xyz")), 1)
            x, y, _, slope = model.curve(d, {})
            np.testing.assert_allclose(x, y, atol=1.e-10)
            np.testing.assert_allclose(slope, 1., atol=1.e-10)
            v = {sh.LOW: 3., "input_midtones_ev": .25, "midtone_contrast": .5, model.LEVEL: 17.}
            jax_curve = sh.curve(d, sh.parameters(d, v))
            for x, y in zip(jax_curve, model.curve(d, v), strict=True):
                np.testing.assert_allclose(x, y, atol=1.e-10)

    def test_brightness_and_black_invert(self):
        n = np.r_[0., np.geomspace(1.e-5, 100., 203)]
        for key in model.IDS:
            d = model.design(key)
            v = {sh.LOW: 4., "input_midtones_ev": .3, "midtone_contrast": .3, model.LEVEL: 9.}
            j = study.tone(n, model.curve(d, v))
            light = study.tone(n, model.curve(d, v | {sh.LOW: 3.}))
            if d.law != "harmonic":
                self.assertGreaterEqual((light - j).min(), -1.e-12)
                self.assertGreater((light - j).max(), .01)
            y = model.black(d, np.r_[-j[:0:-1], j], v[model.LEVEL])
            self.assertTrue(np.all(np.diff(y) > 0.))
            self.assertAlmostEqual(y[len(j) - 1], v[model.LEVEL])
            np.testing.assert_allclose(model.black(d, y, v[model.LEVEL], inverse=True), np.r_[-j[:0:-1], j], atol=3.e-12)

    def test_learned_rule_is_finite(self):
        data = model.calibration()
        self.assertEqual(len(data["fits"]), 9)
        for row in data["fits"]:
            self.assertTrue(np.isfinite([row[k] for k in ("power", "residual", "predicted", "leave_one_out")]).all())

    def test_confirm_a_distinct_black_falloff_when_fit_allows(self):
        rows = {key: dict(fit=dict(eligible=False, mean=10.), penalty=0.) for key in model.IDS}
        rows["fixed-30"] = dict(fit=dict(eligible=True, mean=3.), penalty=.04)
        rows["power25-30"] = dict(fit=dict(eligible=True, mean=4.), penalty=.1)
        self.assertEqual(fit_data.falloff(dict(next=["power375-45", "power50-45"], models=rows)), ["fixed-30"])
        self.assertEqual(fit_data.falloff(dict(next=["power375-45", "fixed-30"], models=rows)), [])
