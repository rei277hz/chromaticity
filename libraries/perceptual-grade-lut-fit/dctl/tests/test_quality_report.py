"""Check the FP32 host and FP64 reference results in the generated precision report."""
import json
import os
from pathlib import Path
import unittest


class QualityReportTest(unittest.TestCase):
    def test_precision_limits(self):
        folder = Path(os.environ["REPORT"])
        report = json.loads((folder / "report.json").read_text())
        summary = (folder / "summary.md").read_text()
        self.assertEqual(report["model"], os.environ["MODEL"])
        self.assertEqual(report["xyz_relative_limit"], .001)
        self.assertEqual(report["xyz_absolute_floor"], 1.e-7)
        self.assertTrue(report["passed"])
        self.assertEqual(set(report["results"]), {
            "open", "inverse", "open_round_trip", "inverse_round_trip", "ap1", "rec2020", "rec709",
        })
        for name, row in report["results"].items():
            with self.subTest(mode=name):
                worst = row["worst"]
                pairs = zip(worst["actual"], worst["expected"], strict=True)
                error = max(abs(x - y) for x, y in pairs)
                limit = max(1.e-7, .001 * max(map(abs, worst["expected"])))
                self.assertAlmostEqual(worst["tolerance"], limit, delta=limit * 2.e-7)
                self.assertEqual(worst["absolute_error"], error)
                self.assertGreaterEqual(row["maximum_absolute_error"], error)
                ratio = error / worst["tolerance"]
                self.assertEqual(row["maximum_tolerance_fraction"], ratio)
                self.assertIn(f"| {error:.6g} | {worst['tolerance']:.6g} | {ratio:.3%} | 0 |", summary)
        fp64 = report["fp64_reference_round_trip"]
        self.assertEqual(fp64["space"], "AP1")
        self.assertEqual(fp64["tolerance"], 2.e-8)
        self.assertLessEqual(fp64["maximum_normalized_error"], fp64["tolerance"])
        self.assertEqual(fp64["failed_pixels"], 0)
        self.assertIn(f"**{fp64['tolerance']:g}**", summary)
