"""Disambiguate UI-coordinate derivatives, travel constraints and tie handling."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import jmh_control_study as study, jmh_controls as mc
from color_tools.perceptual_grade_lut_fit import b02_tone, jmh_shadow as sh


class StudyTests(unittest.TestCase):
    def test_current_and_linear(self):
        values = {sh.LOW: 1., "shadow_contrast": .3}
        np.testing.assert_allclose(study.jacobian("current", values), np.eye(5)[[1, 0, 2, 3, 4]], atol=1.e-9)
        expected = np.array([[0., 1.], [1., .75]])
        np.testing.assert_allclose(study.jacobian("linear-tangent-0.75", values)[:2, :2], expected, atol=1.e-9)
        for name in ("input_midtones_ev", "midtone_contrast"):
            k = study.EDIT.index(name)
            self.assertGreater(abs(study.jacobian("crossing-6", values)[k, 1]), 1.e-4)
        # Holding a fixed normalized Brightness and Toe can move the source with Midtones.
        self.assertGreater(study.jacobian("fixed-tangent-1", values)[2, 0], 0.)

    def test_neutral_direction_and_unavailable_edits(self):
        d = sh.design("current")
        for values in ({}, sh.mixed(d), {sh.LOW: 6., "shadow_contrast": 3.}):
            curve = sh.curve(d, sh.parameters(d, values))
            out = mc.neutral(study.REFERENCE * np.exp2(study.EV))
            source = b02_tone.remap(out, curve, 12, inverse=True)
            np.testing.assert_allclose(study.tone(source, mc.curve(values)), out, atol=1.e-11)
            test = study.finite("current", values, source)
            self.assertAlmostEqual(test["broad_direction"], 1.)
            self.assertLess(test["direction"], test["broad_direction"])
            self.assertGreater(test["deep_reversed"], .3)
            self.assertEqual(test["travel"], .75 if values.get("shadow_contrast") == 3. else 1.)
            self.assertEqual(len(test["edits"]) + len(test["blocked"]), 8)
        # The low tangent has opposite signs on the two sides of the moving knot.
        low = mc.curve(values)[0][1]
        at = np.array([low * .9, low, low * 1.1])
        y = study.tone(at, mc.curve(values))
        x = study.tone(at, mc.curve(values | {"shadow_contrast": 2.}))
        np.testing.assert_array_equal(np.sign(y - x), [-1., 0., 1.])

    def test_no_credit_for_dead_controls(self):
        zero = np.zeros((2, len(study.EV)))
        stats = study.bands(zero, zero, study.BANDS[0])
        self.assertEqual((stats["direction"], stats["isolation"]), (0., 0.))
        result = study.response("current", {}, np.zeros((5, 4, 3)), np.full(4, .25), np.ones(4, bool))
        self.assertEqual((result["unique"], result["reach"]), (0., 0.))

    def test_ranks_are_family_specific(self):
        models = {}
        for group in ("fixed", "coupled"):
            for i, value in enumerate([.5, .5, 1.]):
                models[group + str(i)] = dict(family=group, summary=dict.fromkeys(study.CRITERIA, value))
        models["current"] = dict(family="current")
        result = study.rank(models)
        self.assertEqual(result, {"fixed": "fixed2", "coupled": "coupled2"})
        self.assertEqual(models["fixed0"]["score"], .25)
        self.assertNotIn("score", models["current"])
