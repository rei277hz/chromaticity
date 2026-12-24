"""Paired order metrics, stored locations and frozen selection."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_interleave, alt_order_place, alt_order_report as study, alt_orders,
)


class OrderReportTest(unittest.TestCase):
    def test_coverage(self):
        errors = np.array([[2., 0., 0.], [1., 0., 0.], [10., 0., 0.]])
        mask = np.array([True, True, False])
        result = study.statistics(errors, mask, np.array([0., 1., 0.]), np.ones(3, bool))
        self.assertEqual(result["photo"]["loss"], 1.)
        self.assertEqual(result["uniform"]["loss"], 2.5)
        one = study.statistics(errors, mask, np.array([0., 1., 0.]), np.array([False, True, True]))
        self.assertEqual([v["worst_vertex"] for v in one.values()], [1, 1])

    def test_paired_report(self):
        codes = [*alt_orders.MANDATORY[:7], "eHTDBNSCe"]
        rows = []
        values = {"loss": 2., "mean_delta_e": 1., "p95_delta_e": 3.}
        parts = dict.fromkeys(("photo", "uniform"), values)
        fits = dict.fromkeys(("photo", "uniform"), dict(fit=parts, holdout=parts, validation=parts, passed=True))
        targets = {str(i): {"mode": "aces" if i < 7 else "xyz", "values": fits} for i in range(9)}
        for code in codes:
            layout = alt_order_place._locations(alt_order_place._seed(code))
            design = alt_interleave.Design(code, tuple(layout))
            rows.append({"chart": "source", "validation_chart": "independent", "design": design.fields(),
                         "targets": targets, "layout": study._layout(design), "placement": {}})
        selection = {"next": codes, "locations": {r["design"]["order"]: r["design"]["locations"] for r in rows}}
        result = study.collect(rows, selection)
        self.assertEqual(result["next"], [])
        self.assertEqual(result["layout"][codes[-1]]["shares"], {"e": .5})
        self.assertEqual(result["layout"][codes[-1]]["black_negative_fraction"], .5)
        self.assertIn("1000.00", study.markdown(result))
        with self.assertRaises(ValueError):
            study.collect(rows[::-1], selection)
