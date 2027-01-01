"""Elimination is decided from the frozen settings and training inputs alone."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import b02_tone, jmh_control_study as old, jmh_controls as mc
from color_tools.perceptual_grade_lut_fit import jmh_joint as joint, jmh_joint_study as study, jmh_shadow as sh


def ramp(values):
    output = mc.neutral(old.REFERENCE * np.exp2(old.EV))
    d = sh.design("current")
    curve = sh.curve(d, sh.parameters(d, values))
    return np.asarray(b02_tone.remap(output, curve, 12, inverse=True))


class StudyTests(unittest.TestCase):
    def test_eliminated_reversal_and_blocked_baseline(self):
        reset = ramp({})
        for key in study.REFERENCES:
            row = study.finite(key, {}, reset)
            self.assertIn(["brightness", .5], row["wrong"])
        values = next(r["controls"] for r in sh.frozen()["model"]["fits"]
                      if r["grade"] == "evm2-rgc-5219-evp2-rgc-2383fix")
        source = ramp(values)
        self.assertIn(["toe", .5], study.finite("crossing-6", values, source)["blocked"])
        pinned = study.finite("secant-0.875-0-pin", values, source)
        self.assertLess(pinned["spill"], 1.e-12)
        self.assertFalse(pinned["blocked"] or pinned["weak"] or pinned["wrong"] or pinned["progression"])
        self.assertGreater(study.finite("secant-0.875-0-free", values, source)["spill"], .025)
        self.assertTrue(study.finite("secant-1-0-pin", values, source)["blocked"])

    def test_local_jacobian_includes_tangent_compensation(self):
        values = sh.mixed(sh.design("current"))
        key = "bounded-0.5-0.25-pin"
        jac = study.jacobian(key, values)
        self.assertTrue(np.all(np.abs(jac[:2, 3]) > 1.e-6))
        self.assertTrue(np.isfinite(jac).all())
        self.assertGreater(abs(np.linalg.det(jac)), 1.e-3)
        self.assertEqual(study.jacobian("bounded-0.5-0.25-free", values)[1, 3], 0.)
        # A combined finite change exercises both controls and both Midtone adjustments.
        direction = np.array([.5, .2, .7, -.3, 0.])
        eps = 1.e-6
        def moved(h):
            ui = joint.encode(key, values) + h * direction[[0, 1, 3]]
            point = values | {"input_midtones_ev": values["input_midtones_ev"] + h * direction[2]}
            result = joint.decode(key, point, *ui)
            return np.array([result[n] for n in old.PHYSICAL])
        np.testing.assert_allclose((moved(eps) - moved(-eps)) / (2 * eps), direction @ jac, atol=1.e-7)

    def test_only_distinct_passing_adjustments(self):
        models = {}
        source = ramp({})
        for i, key in enumerate(("bounded-0-0-pin", "bounded-0-0.25-pin", "secant-0.875-0-pin")):
            row = study.finite(key, {}, source)
            row.update(unique=.1 * i, cosine=-.8)
            models[key] = dict(looks={"example": row})
            study.summarize(models[key])
        selected = study.select(models)
        self.assertEqual(len(selected["front"]), 1)
        a, b, c = models
        self.assertEqual(selected["finalists"], {"brightness": [c, b], "toe": [c, b]})
        models[c]["failures"] = ["spill"]
        self.assertEqual(study.select(models)["finalists"], {"brightness": [b, a], "toe": [b]})
        self.assertEqual(study.select({})["finalists"], {"brightness": [], "toe": []})
