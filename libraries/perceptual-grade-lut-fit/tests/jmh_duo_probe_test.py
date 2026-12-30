"""Exercise two-control metrics and finite edits against the research model."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import jmh_duo_probe as probe


class DuoProbeTests(unittest.TestCase):
    def test_response_drops_toe_but_keeps_midtone_neighbors(self):
        axes = np.eye(4)
        self.assertEqual(probe.response(axes)["unique"], [1., 1.])
        axes[1] = axes[3]
        result = probe.response(axes @ axes.T)
        self.assertEqual(result["overlap"], [0.])
        self.assertEqual(result["unique"], [1., 0.])
        axes[1] = -axes[0]
        result = probe.response(axes @ axes.T)
        self.assertEqual(result["overlap"], [1.])
        self.assertEqual(result["unique"], [0., 0.])
        axes[1] = 0.
        self.assertEqual(probe.response(axes @ axes.T)["unique"], [1., 0.])

    def test_reversal_and_endpoint_calibration(self):
        exact, _, reached = probe._calibrate(lambda d: d, .2)
        self.assertEqual(exact[2], (.2, .2))
        self.assertEqual(reached, .2)
        partial, reason, reached = probe._calibrate(lambda d: d, .15)
        self.assertEqual(set(partial), {1})
        self.assertEqual(reason, "travel")
        self.assertEqual(reached, .15)
        reversal, reason, reached = probe._calibrate(lambda d: 0. if d < .005 else 10 * d, 1.)
        self.assertFalse(reversal)
        self.assertEqual(reason, "reversal")
        self.assertEqual(reached, 0.)

    def test_matching_splits_and_influential_samples(self):
        delta = np.zeros((4, 3, 3))
        delta[0, 1, 0] = 10.
        delta[1, 1, 0] = -10.
        delta[0, 0, 0] = 1.
        delta[1, 2, 1] = 1.
        result = probe._groups(delta, np.array([[0., 0., 0.], [0., -1., 0.], [1., 1., 1.]]),
                               np.array([.25, .5, .25]))
        self.assertEqual(result["signed"]["weight"], .5)
        self.assertEqual(result["nonnegative"]["weight"], .5)
        self.assertGreater(result["all"]["max_pixel_fraction"], .99)
        self.assertGreater(result["all"]["overlap"][0], .99)
        self.assertEqual(result["all"]["without_peaks"]["overlap"], [0.])

    def test_black_floor_and_round002_preservation(self):
        d = probe.model.design("current")
        grade = probe.sh.frozen()["model"]["fits"][0]["controls"]
        row = probe.finite(d, grade)
        self.assertGreater(len(row["edits"]), 0)
        self.assertAlmostEqual(row["black_leak"], row["raw_leak"], places=12)
        old = probe.joint.encode(probe.tri.BASE, grade)
        for edit in row["edits"]:
            changed = edit["controls"]
            step = edit["delta"]
            if edit["control"] == "black":
                self.assertAlmostEqual(changed[probe.LEVEL] - grade[probe.LEVEL], step)
            else:
                self.assertEqual(changed[probe.LEVEL], grade[probe.LEVEL])
                self.assertAlmostEqual(grade[probe.BRIGHTNESS] - changed[probe.BRIGHTNESS], step)
                np.testing.assert_allclose(probe.joint.encode(probe.tri.BASE, changed)[1:], old[1:], atol=1.e-10)

    def test_short_black_falloff_does_not_lift_upper_shadows_as_far(self):
        standard = probe.model.design("fixed-45")
        compact = probe.model.design("fixed-12")
        row = probe.finite(standard, {})
        short = probe.finite(compact, {})
        self.assertAlmostEqual(row["black_leak"], row["raw_leak"], places=12)
        self.assertLess(short["black_leak"], short["raw_leak"])
        self.assertEqual(short["travel"]["black:-1"]["reason"], "floor endpoint")
        self.assertEqual(short["wrong"], 0)
        self.assertLess(short["spill"], .025)

    def test_toe_reference_jacobian_and_finite_path(self):
        d = probe.model.design("current")
        values = probe.sh.frozen()["model"]["fits"][0]["controls"]
        before = probe.joint.encode(probe.tri.BASE, values)
        _, _, matrix = probe._jacobian(d, values, toe=True)
        step = 1.e-5
        plus, minus = (probe.joint.matched(probe.tri.BASE, values, "toe", direction * step)
                       for direction in (-1, 1))
        expected = [(plus[key] - minus[key]) / (2. * step) for key in probe.study.physical("current")]
        np.testing.assert_allclose(matrix[1], expected, rtol=1.e-7, atol=1.e-8)

        row = probe.finite(d, values, toe=True)
        slope = probe.mc.curve(values)[3][0]
        self.assertEqual(len(row["toe_steps"]), 4)
        self.assertTrue(any(not e["blocked"] for e in row["toe_steps"]))
        for edit in row["toe_steps"] + row["edits"]:
            if edit.get("blocked") or edit.get("control") == "black":
                continue
            moved = edit["controls"]
            after = probe.joint.encode(probe.tri.BASE, moved)
            np.testing.assert_allclose([after[0], after[2]], [before[0], before[2]], atol=1.e-9)
            self.assertAlmostEqual(np.log2(probe.mc.curve(moved)[3][0] / slope), -edit["toe"])
            self.assertEqual(moved[probe.LEVEL], values[probe.LEVEL])

    def test_toe_steps_separate_slope_and_broad_requests(self):
        d = probe.model.design("toe-arc-30")
        values = {probe.LEVEL: .5}
        row = probe.finite(d, values, toe=True)
        for edit in row["toe_steps"]:
            self.assertFalse(edit["blocked"] or edit["wrong"])
            self.assertLess(edit["spill"], 1.e-10)
            self.assertAlmostEqual(edit["slope"], -edit["toe"])
            self.assertGreater(edit["slope"] * edit["band"], 0.)
            self.assertEqual(edit["controls"][probe.LEVEL], .5)
        for edit in row["edits"]:
            if edit["control"] == "brightness":
                self.assertLess(edit["toe"] * edit["direction"], 0.)
                self.assertLessEqual(abs(edit["amount"] / (.1 * edit["size"]) - 1.), .02)
        lo = probe.mc._context(values)[2][0]
        endpoint = probe.finite(d, values | {probe.BRIGHTNESS: lo}, toe=True)
        self.assertEqual([e["toe"] for e in endpoint["toe_steps"] if e["blocked"]], [-.25, -.5])
        self.assertEqual(endpoint["travel"]["brightness:+1"]["reason"], "travel")
        summary = probe._toe_summary(dict(reset=row, endpoint=endpoint))
        self.assertEqual(summary["-0.25"]["blocked"], 1)
        self.assertEqual(summary["-0.25"]["mean_band"], row["toe_steps"][0]["band"])
        self.assertEqual(summary["+0.25"]["wrong"], 0)
