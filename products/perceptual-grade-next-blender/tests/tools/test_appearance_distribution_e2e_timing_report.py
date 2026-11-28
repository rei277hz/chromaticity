import json
from pathlib import Path
import tempfile
import unittest

from tools.perceptual_grade.reports.appearance_distribution_e2e_timing_report import (
    MEASUREMENTS,
    summary,
    summarize_breakdown,
    summarize_scenarios,
    validate_profile,
    validate_scenarios,
    write_report,
)


def sample(value=0.1):
    result = {measurement: value for measurement in MEASUREMENTS}
    result.update(
        fresh_appearance_capture=True,
        appearance_capture_jobs=1,
        capture_jobs=[{"started_after_edit": True}],
    )
    return result


def scenarios():
    return [
        {"name": "grade_only", "dependent_stack": False, "samples": [sample()]},
        {"name": "grade_with_dependent_stack", "dependent_stack": True,
         "samples": [sample(0.2)]},
    ]


class AppearanceDistributionE2ETimingReportTests(unittest.TestCase):
    def test_summary_uses_nearest_rank_and_rejects_invalid_samples(self):
        self.assertEqual(summary(range(1, 101)), {
            "count": 100,
            "p50_seconds": 50.,
            "p95_seconds": 95.,
            "maximum_seconds": 100.,
        })
        with self.assertRaises(ValueError):
            summary((0.1, float("nan")))

    def test_scenarios_summarize_end_to_end_milestones(self):
        result = summarize_scenarios(scenarios())
        self.assertEqual(result["grade_only:edit_to_exact_draw_seconds"]["p50_seconds"], 0.1)
        self.assertEqual(
            result["grade_with_dependent_stack:capture_to_exact_draw_seconds"]["count"], 1,
        )

    def test_breakdown_summarizes_capture_worker_and_preview_stages(self):
        data = scenarios()
        data[0]["samples"][0]["runtime_timings"] = [
            {"stage": "appearance_preview", "duration_seconds": 0.01},
            {"stage": "capture_render", "duration_seconds": 1.2},
        ]
        result = summarize_breakdown(data)
        self.assertEqual(
            result["grade_only:capture_render"]["p50_seconds"], 1.2,
        )
        self.assertEqual(result["grade_only:appearance_preview"]["count"], 1)

    def test_validation_requires_fresh_capture_for_each_measured_edit(self):
        data = scenarios()
        validate_scenarios(data, 1)
        data[1]["samples"][0]["fresh_appearance_capture"] = False
        with self.assertRaisesRegex(ValueError, "fresh appearance capture"):
            validate_scenarios(data, 1)

    def test_report_documents_appearance_recapture_and_exact_draw(self):
        report = {
            "completed": True,
            "blender": "test",
            "gpu": {"backend": "OPENGL", "renderer": "llvmpipe"},
            "profile": {"warmup_runs": 2, "measured_runs": 1},
            "scenarios": scenarios(),
        }
        with tempfile.TemporaryDirectory() as directory:
            write_report(directory, report)
            output = Path(directory)
            saved = json.loads((output / "report.json").read_text())
            markdown = (output / "report.md").read_text()
        self.assertEqual(saved["summary"]["grade_only:edit_to_exact_draw_seconds"]["count"], 1)
        self.assertIn("fresh appearance capture and render", markdown)
        self.assertIn("capture to exact draw", markdown)

    def test_profile_rejects_empty_iterations_warmup_or_timeout(self):
        validate_profile(10, 2, 600.)
        for profile in ((0, 2, 600.), (10, 0, 600.), (10, 2, 0.)):
            with self.subTest(profile=profile):
                with self.assertRaises(ValueError):
                    validate_profile(*profile)


if __name__ == "__main__":
    unittest.main()
