"""Exercise matched Follow reports and known signatures of the shape audit."""
from copy import deepcopy
from dataclasses import replace
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import b25_follow_model, b25_follow_report, b25_follow_shape, b25_model
from color_tools.perceptual_grade_lut_fit.b25_follow_report import BASELINE, CONTINUOUS, FIXED, REFITTED


BREAKS = (0., 15., 55., 100., 125.)


def known_curve(t):
    # Two nonzero curvature signs before the first knot, then a change
    # in slope at the Midtones anchor. The curve stays continuous.
    x = t[:, None]
    q = np.array(b25_follow_shape.GUIDES)
    y = q + .001 * (x - .075)**3 + .04 * np.maximum(x - .55, 0.)
    first = np.broadcast_to(.003 * (x - .075)**2 + .04 * (x > .55), y.shape)
    second = np.broadcast_to(.006 * (x - .075), y.shape)
    return y, first, second


def records():
    d = b25_model.design()
    follow = b25_follow_model.design_from(d)
    refitted = replace(follow, locations=(*follow.locations[:6], 60., *follow.locations[7:]))
    designs = (b25_follow_report.A02_1000.fields(), d.fields(), follow.fields(), refitted.fields())
    grades = [dict(grade=f"grade-{i}", mode="xyz" if i < 2 else "aces", normalizer=1. + i)
              for i in range(9)]
    inputs = [dict(grade=g["grade"], mode=g["mode"], recipe="B22", photo_count=100,
                   weights_sha256="weights", corpus_sha256="corpus", chart_sha256="training")
              for g in grades]
    audits = dict(grade_endpoints=0, grade_blocked=0, grade_near=1, output_endpoints=0, roundtrip_failures=0)
    rows, replay = [], []
    for i, design in enumerate(designs):
        row = []
        scores = {}
        for n, (g, info) in enumerate(zip(grades, inputs, strict=True)):
            ratio = 1. - .01 * i * (n + 1)
            row.append(dict(g, fit=ratio, holdout=ratio * (n + 1), uniform_holdout=ratio,
                            controls={"grade": {"color_follows_contrast": .4}}))
            scores[g["grade"]] = dict(inputs=dict(info, chart_sha256="independent"),
                                      validation=ratio, uniform_validation=ratio)
        rows.append(dict(code=b25_follow_report.A02_CODE if i == 0 else "B25", design=design,
                         inputs=inputs, grades=row, audit=audits, budget=[4, 200]))
        replay.append(dict(design=design, grades=scores))
    return rows, replay, dict(inputs=inputs, source=follow.fields(), next=[dict(design=refitted.fields())],
                              blocked=None)


def measure(layout, rows):
    sample = b25_follow_shape.measure(known_curve, BREAKS)
    return {g["grade"]: sample for g in rows}


class FollowReportTests(unittest.TestCase):
    def test_shape_counts_knots_and_curvature(self):
        result = b25_follow_shape.measure(known_curve, BREAKS)
        self.assertEqual(result["curvature_reversals"], 3)
        self.assertEqual(result["slope_jumps"], 3)
        np.testing.assert_allclose(result["knots"][1]["slope_jump"], .04, atol=1.e-10)
        self.assertLess(result["maximum_value_jump"], 1.e-12)
        self.assertEqual(b25_follow_shape.reversals([1., 1.e-9, -1., 0., 1.]), 2)
        self.assertEqual(b25_follow_shape.reversals([0., 1.e-8, -1.e-8]), 0)

    def test_actual_t17_shape(self):
        d = b25_follow_model.design()
        z = d.origin.copy()
        z[b25_follow_model.FOLLOW] = .8
        neutral = b25_follow_shape.audit(d, [dict(grade="neutral", mode="xyz", unit=z)])["neutral"]
        np.testing.assert_allclose(neutral["curves"]["saturation"],
                                   np.tile(b25_follow_shape.GUIDES, (5, 65, 1)), atol=1.e-12)
        self.assertEqual(neutral["slope_jumps"], 0)
        self.assertEqual(neutral["curvature_reversals"], 0)
        z[9] += .03
        moved = b25_follow_shape.audit(d, [dict(grade="moved", mode="xyz", unit=z)])["moved"]
        self.assertGreater(moved["slope_jumps"], 0)
        self.assertLess(moved["maximum_value_jump"], 1.e-8)

    def test_matched_report_and_plot(self):
        report = b25_follow_report.collect(*records(), auditor=measure)
        self.assertEqual(list(report["models"]), [BASELINE, CONTINUOUS, FIXED, REFITTED])
        fixed = report["models"][FIXED]
        self.assertEqual(len(fixed["coordinates"]), 9)
        self.assertEqual(len(fixed["follow_shape"]), 9)
        m = fixed["against"][BASELINE]
        self.assertAlmostEqual(m["holdout"], -10.)
        self.assertAlmostEqual(m["worst"], -2.)
        self.assertEqual(m["worst_grade"], "grade-0")
        self.assertAlmostEqual(m["modes"]["xyz"]["holdout"], -3.)
        self.assertAlmostEqual(m["modes"]["aces"]["validation"], -12.)
        summary = "\n".join(b25_follow_report.summary(report))
        self.assertIn("Independent 512", summary)
        self.assertIn("ACES display", summary)
        plot = "\n".join(b25_follow_report.plot(report))
        self.assertEqual(plot.count("<svg "), 18)

    def test_blocked_placement_preserves_fixed_result(self):
        rows, replay, placement = records()
        rows[-1] = replay[-1] = {"unused": True}
        hit = dict(landmark="tone_peak", side="upper", value=100., limit=100., kind="model", cause="test")
        placement.update(next=[], blocked={"0": {"tone_peak:upper": hit}})
        report = b25_follow_report.collect(rows, replay, placement, auditor=measure)
        self.assertNotIn(REFITTED, report["models"])
        self.assertIn("tone_peak upper", "\n".join(b25_follow_report.summary(report)))
        self.assertEqual("\n".join(b25_follow_report.plot(report)).count("<svg "), 9)

    def test_mismatched_returns_and_fixed_layout_fail(self):
        rows, replay, placement = deepcopy(records())
        replay[2]["grades"]["grade-0"]["inputs"]["grade_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "independent chart"):
            b25_follow_report.collect(rows, replay, placement, auditor=measure)
        rows, replay, placement = records()
        rows[2]["design"] = replay[2]["design"] = deepcopy(rows[3]["design"])
        with self.assertRaisesRegex(ValueError, "Fixed Follow"):
            b25_follow_report.collect(rows, replay, placement, auditor=measure)


if __name__ == "__main__":
    unittest.main()
