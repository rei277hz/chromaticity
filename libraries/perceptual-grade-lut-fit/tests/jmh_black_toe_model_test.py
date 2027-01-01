"""Black + Toe shares the JMh knots and has an algebraic response."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import jmh_black_toe_model as model
from color_tools.perceptual_grade_lut_fit import jmh_control_study as control, jmh_controls as mc
from color_tools.perceptual_grade_lut_fit import jmh_duo_study as study, jmh_joint, jmh_shadow as sh, jmh_trio


class ToeTests(unittest.TestCase):
    def test_same_budget_and_exact_reset(self):
        self.assertEqual(len(model.TOE_IDS), 21)
        for key in model.TOE_IDS:
            d = model.design(key)
            self.assertEqual(d.names_for("xyz"), model.design("fixed-30").names_for("xyz"))
            self.assertEqual(len(d.names_for("xyz")), 60)
            self.assertEqual(len(d.names_for("aces")), 63)
            source, target, _, slopes = model.curve(d, {})
            np.testing.assert_allclose(source, target, atol=1.e-11)
            np.testing.assert_allclose(slopes, 1., atol=1.e-11)
            v = {sh.LOW: 3., "input_midtones_ev": .25, "midtone_contrast": .5, model.LEVEL: 17.}
            for a, b in zip(sh.curve(d, sh.parameters(d, v)), model.curve(d, v), strict=True):
                np.testing.assert_allclose(a, b, atol=1.e-10)

    def test_secant_from_reset_reproduces_the_round_002_toe_path(self):
        d = model.design("toe-secant-45")
        for step in (-1., -.5, -.25, .25, .5, 1.):
            reference = jmh_joint.matched(jmh_trio.BASE, {}, "toe", step)
            result = model.curve(d, {sh.LOW: reference[sh.LOW]})
            for a, b in zip(mc.curve(reference), result, strict=True):
                np.testing.assert_allclose(a, b, atol=1.e-10)

    def test_lower_spline_movement_and_slope_across_legal_travel(self):
        for law in model.LAWS:
            d = model.design("toe-" + law + "-30")
            for mid in (mc._MID_EV[0], -3., 0., mc._MID_EV[1]):
                values = {"input_midtones_ev": mid}
                m, _, limits = mc._context(values)
                j = np.geomspace(.0001, m, 513)
                previous = None
                for ev in np.linspace(*limits, 33):
                    curve = model.curve(d, values | {sh.LOW: ev})
                    self.assertGreater(min(curve[3]), 0.)
                    self.assertAlmostEqual(np.log2(curve[3][0]), -mc._depth(ev))
                    pixels = control.tone(j, curve)
                    if previous is not None:
                        self.assertLessEqual(float((pixels - previous).max()), 1.e-10)
                        np.testing.assert_allclose(curve[3][2:], upper, atol=1.e-10)
                    previous = pixels
                    upper = curve[3][2:]

    def test_shortlist_guarantees_secant_and_distinct_laws(self):
        rows = {key: dict(fit=dict(mean=1., worst=2.), penalty=.1, failures=["blocked"])
                for key in ("current", *model.TOE_IDS)}
        for key in ("toe-wide-30", "toe-wide-36", "toe-arc-45", "toe-soft-36"):
            rows[key].update(failures=[], penalty=0.)
        keys = study.toe_candidates(rows)
        self.assertEqual(len(keys), 3)
        self.assertEqual(model.design(keys[0]).law, "secant")
        self.assertEqual(len({model.design(k).law for k in keys}), 3)
        self.assertLess(model.design(keys[-1]).endpoint, 45)
        del rows["toe-lift-30"]
        with self.assertRaises(ValueError):
            study.toe_candidates(rows)
