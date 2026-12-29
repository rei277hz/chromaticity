"""Range recommendations must survive paired replay, with controls isolated."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    linear, pg01_linear_report as report, pg01_matrix as matrix, pg01_range as study,
)


def trial(loss, violations=()):
    return dict(losses=dict(fit=loss, holdout=loss, validation=loss),
                decomposition=dict(violations=list(violations)))


class RangeTests(unittest.TestCase):
    def test_joint_and_individual_evidence(self):
        cases = dict(current=trial(1.), wide=trial(.9, ["yb_balance", "yb_spread"]))
        self.assertFalse(report.evidence(cases)["flagged"])
        cases.update(current_repeat=trial(.8), wide_repeat=trial(.76, ["yb_balance", "yb_spread"]),
                     only_yb_balance=trial(.74, ["yb_balance"]), only_yb_spread=trial(.78, ["yb_spread"]))
        evidence = report.evidence(cases)
        self.assertTrue(evidence["flagged"])
        self.assertEqual(evidence["controls"], ["yb_balance"])
        cases["wide_repeat"]["losses"]["validation"] = .77
        self.assertFalse(report.evidence(cases)["flagged"])
        cases["wide_repeat"] = trial(.70, ["cr_balance"])
        self.assertFalse(report.evidence(cases)["flagged"])

    def test_matched_domain_and_unreachable_cases(self):
        def candidate(balance, loss):
            values = linear.DEFAULTS.copy()
            values[4] = balance
            return dict(objective=loss, decomposition=matrix.decompose(matrix.matrix_from_values(values)))
        rows = [candidate(-2.3, 1.), candidate(-1.2, 2.), candidate(1.8, 3.)]
        self.assertIs(study._paired(rows, matrix.PRODUCT), rows[1])
        self.assertIs(study._paired(rows, study._domain((4,), matrix.EXPANDED)), rows[0])
        self.assertIs(study._paired(rows, study._domain((3,), matrix.EXPANDED)), rows[1])
        self.assertAlmostEqual(report.travel(rows[0]["decomposition"])["yb_balance"][0], -.3)
        self.assertEqual(report.travel(rows[1]["decomposition"])["cr_heading"], "circular")

    def test_matching_primary_chromaticity_does_not_match_spread(self):
        baseline = report.geometry(linear.DEFAULTS)
        np.testing.assert_allclose(baseline["red"]["xy"], [.64, .33], atol=1.e-12)
        np.testing.assert_allclose(baseline["blue"]["xy"], [.15, .06], atol=1.e-12)
        values = linear.DEFAULTS.copy()
        values[6] = 100.
        shifted = report.geometry(values)["blue"]
        self.assertTrue(shifted["reachable"])
        self.assertLess(shifted["spread"], 100. * (.060 - .01) / (.329 - .060))
        values[6] = -50.
        values[8] = 180.
        self.assertFalse(report.geometry(values)["blue"]["reachable"])
