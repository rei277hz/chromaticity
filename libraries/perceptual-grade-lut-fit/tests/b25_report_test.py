"""Check A02_1000 comparison and the rounded B25 selection."""
import copy
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import b25_fit, b25_layout, b25_model, b25_place
from color_tools.perceptual_grade_lut_fit import b25_report as report, control_hue_select as hue
from color_tools.perceptual_grade_lut_fit.a02_highlights import A02_1000, CODE as A02_CODE


def item(loss, fine=0, special=0, worst=None, issues=()):
    row = dict(audit=dict(failures=list(issues)), selection=dict(fine=list(range(fine)), special=list(range(special))),
               against={report.BASELINE: dict(holdout=loss, worst=loss if worst is None else worst, validation=0.)})
    row["failures"] = report.failures(row)
    return row


class ReportTests(unittest.TestCase):
    def test_joint_limits_and_ties(self):
        pool = dict(fast=item(0., fine=1), simple=item(1.), special=item(1., special=1),
                    outside=item(1.01, special=2), stopped=item(-2., issues=["blocked"]))
        self.assertEqual(report.rank(pool)["selected"], "special")
        pool["special"]["against"][report.BASELINE]["validation"] = 500.
        pool["special"]["against"][report.CONTINUOUS] = dict(holdout=100., worst=100.)
        self.assertFalse(report.failures(pool["special"]))
        self.assertEqual(report.rank(pool)["selected"], "special")
        self.assertFalse(item(5., worst=20.)["failures"])
        for key, v in (("holdout", 5.01), ("worst", 20.01)):
            trial = copy.deepcopy(pool["special"])
            trial["against"][report.BASELINE][key] = v
            self.assertTrue(report.failures(trial))
        bad = dict(stopped=pool["stopped"], high=item(6.), closest=item(5.01))
        self.assertEqual(report.rank(bad), dict(selected=None, ranking=["closest", "high", "stopped"]))

    def test_paired_losses(self):
        a = [dict(grade=str(k), mode="xyz", normalizer=1., holdout=v, fit=v, uniform_holdout=v)
             for k, v in enumerate((1., 100.))]
        b = copy.deepcopy(a)
        b[0]["holdout"] = 1.2
        b[1]["holdout"] = 90.
        m = report.compare(dict(grades=b), dict(grades=a))
        self.assertAlmostEqual(m["holdout"], 5.)
        self.assertEqual(m["worst_grade"], "0")
        with self.assertRaises(ValueError):
            report.compare(dict(grades=b[::-1]), dict(grades=a))

    def test_decision_compares_only_with_the_canonical_reference(self):
        continuous = b25_model.design()
        placed = b25_layout.seed(continuous, 1)
        v = b25_layout.Domain(placed).base.tolist()
        inputs = [dict(grade="open")]

        def row(d, score, **extra):
            return dict(inputs=inputs, design=d.fields(), audit=dict(failures=[]),
                        grades=[dict(grade="open", mode="xyz", normalizer=1., start=None,
                                     fit=score, holdout=score, uniform_holdout=score)], **extra)

        shortlist = dict(inputs=inputs, continuous=continuous.fields(),
                         next=[dict(v=v, design=placed.fields(), legal=True, fine=[], special=[])])
        rows = [row(A02_1000, 2., code=A02_CODE), row(continuous, 1.), row(placed, 2.1)]
        result = report.decide(shortlist, rows, "B25")
        self.assertEqual(list(result["references"]), [report.BASELINE])
        self.assertEqual(result["selected"], "B25-000")
        self.assertEqual(result["continuous"]["design"], continuous.fields())
        self.assertEqual(list(result["models"]["B25-000"]["against"]), [report.BASELINE])
        bad = copy.deepcopy(rows)
        bad[0]["design"] = continuous.fields()
        with self.assertRaisesRegex(ValueError, "Unexpected baseline"):
            report.decide(shortlist, bad, "B25")

    def test_matched_initial_settings(self):
        reference = b25_model.design()
        for mode in ("xyz", "aces"):
            original = list(b25_fit.starts(reference, mode))
            for i in range(4):
                d = b25_layout.seed(reference, i)
                self.assertEqual(len(report.coordinates(d)), 14)
                for (_, _, unit), (_, _, start) in zip(b25_fit.starts(d, mode), original, strict=True):
                    def physical(design, z):
                        return b25_model.controls(design, b25_model.decode(z, design.mask(mode), design), mode)
                    expected, actual = physical(reference, start), physical(d, unit)
                    np.testing.assert_allclose(list(actual["grade"].values()),
                                               list(expected["grade"].values()), atol=1.e-10)
                    self.assertEqual(expected["output"], actual["output"])

    def test_grade_penalty_in_placement_coordinates(self):
        d = b25_model.design()
        penalty = b25_place.penalty(d)
        unit = d.origin.copy()
        unit[0] = .025
        z = hue.encode_destinations(unit, hue.study.CENTERS)
        value, grad = penalty(z)
        self.assertGreater(value, 0.)
        delta = np.zeros_like(z)
        delta[0] = 1.e-7
        self.assertAlmostEqual((penalty(z + delta)[0] - penalty(z - delta)[0]) / 2.e-7, grad[0], places=5)
        np.testing.assert_array_equal(grad[b25_model.OUTPUT], 0.)
        z[b25_model.OUTPUT] = [1., 0., 1.]
        self.assertEqual(value, penalty(z)[0])
