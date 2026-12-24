import json
from pathlib import Path
import tempfile
import unittest

from tools.perceptual_grade.reports.appearance_distribution_timing_report import (
    summary,
    summarize_workloads,
    validate_profile,
    write_report,
)


class AppearanceDistributionTimingReportTests(unittest.TestCase):
    def test_summary_uses_nearest_rank_and_rejects_invalid_samples(self):
        self.assertIsNone(summary([]))
        self.assertEqual(summary(range(1, 101)), {
            "count": 100,
            "p50_seconds": 50.,
            "p95_seconds": 95.,
            "maximum_seconds": 100.,
        })
        with self.assertRaises(ValueError):
            summary((0.1, float("nan")))

    def test_workloads_summarize_grade_transform_and_both_plots(self):
        report = {"workloads": [{
            "name": "typical_96x64",
            "dimensions": [96, 64],
            "cached_samples": 96 * 64,
            "samples": [
                {
                    "grade_transform_seconds": 0.01,
                    "tone_histogram_seconds": 0.02,
                    "appearance_distribution_seconds": 0.04,
                    "combined_calculation_seconds": 0.07,
                },
                {
                    "grade_transform_seconds": 0.02,
                    "tone_histogram_seconds": 0.03,
                    "appearance_distribution_seconds": 0.06,
                    "combined_calculation_seconds": 0.11,
                },
            ],
        }]}
        result = summarize_workloads(report["workloads"])
        self.assertEqual(result["typical_96x64:combined_calculation_seconds"]["p50_seconds"], 0.07)
        self.assertEqual(result["typical_96x64:appearance_distribution_seconds"]["maximum_seconds"], 0.06)

    def test_report_documents_calculation_only_boundary(self):
        report = {
            "completed": True,
            "blender": "test",
            "profile": {"warmup_runs": 10, "measured_runs": 2},
            "workloads": [{
                "name": "typical_96x64",
                "dimensions": [96, 64],
                "cached_samples": 96 * 64,
                "samples": [{
                    "grade_transform_seconds": 0.01,
                    "tone_histogram_seconds": 0.02,
                    "appearance_distribution_seconds": 0.04,
                    "combined_calculation_seconds": 0.07,
                }],
            }],
        }
        with tempfile.TemporaryDirectory() as directory:
            write_report(directory, report)
            output = Path(directory)
            saved = json.loads((output / "report.json").read_text())
            markdown = (output / "report.md").read_text()
        self.assertEqual(saved["summary"]["typical_96x64:combined_calculation_seconds"]["count"], 1)
        self.assertIn("excludes task scheduling", markdown)
        self.assertIn("deterministic synthetic", markdown)
        self.assertIn("after the complete Grade and RGB Output", markdown)
        self.assertIn("typical_96x64:appearance_distribution_seconds", saved["summary"])

    def test_profile_requires_positive_warmups(self):
        validate_profile(100, 10, 180.)
        for profile in ((0, 10, 180.), (100, 0, 180.), (100, 10, 0.)):
            with self.subTest(profile=profile):
                with self.assertRaises(ValueError):
                    validate_profile(*profile)


if __name__ == "__main__":
    unittest.main()
