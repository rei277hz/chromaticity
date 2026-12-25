import json
from pathlib import Path
import tempfile
import unittest

from tools.perceptual_grade.reports.appearance_distribution_e2e_timing_report import (
    MEASUREMENTS,
    summary,
    summarize_breakdown,
    summarize_drag,
    summarize_scenarios,
    validate_profile,
    validate_scenarios,
    write_report,
)


def sample(value=0.1):
    result = {measurement: value for measurement in MEASUREMENTS}
    result.update(
        appearance_capture_jobs=0,
        appearance_capture_tasks=0,
        source_capture_jobs_after_edit=0,
        source_recapture_tasks_after_edit=0,
        cached_input_analysis_tasks_after_edit=1,
    )
    return result


def scenarios():
    return [
        {"name": "grade_only", "dependent_stack": False,
         "source_capture": {"task_to_current_publish_seconds": 0.5,
                            "input_capture_jobs": 1}, "samples": [sample()]},
        {"name": "grade_with_dependent_stack", "dependent_stack": True,
         "source_capture": {"task_to_current_publish_seconds": 0.6,
                            "input_capture_jobs": 1}, "samples": [sample(0.2)]},
    ]


def drag_edit(started, published=None, drawn=None):
    return {
        "edit_started_ns": started,
        "appearance_publish_ns": published,
        "appearance_draw_ns": drawn,
        "input_capture_task_count": 1,
        "source_capture_job_count": 0,
        "input_capture_tasks_without_cached_samples": 0,
    }


def drag_stream(*edits):
    return {"edits": edits, "captured_samples_per_generation": 80000, "lagging_draws": 1}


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
        self.assertEqual(
            result["grade_only:edit_to_appearance_draw_seconds"]["p50_seconds"], 0.1,
        )
        self.assertEqual(
            result["grade_with_dependent_stack:edit_to_appearance_publish_seconds"]["count"], 1,
        )

    def test_breakdown_summarizes_capture_and_cached_plot_stages(self):
        data = scenarios()
        data[0]["samples"][0]["runtime_timings"] = [
            {"stage": "grade_transform", "duration_seconds": 0.02},
            {"stage": "tone_histogram", "duration_seconds": 0.01},
            {"stage": "appearance_distribution", "duration_seconds": 0.01},
            {"stage": "capture_render", "duration_seconds": 1.2},
        ]
        result = summarize_breakdown(data)
        self.assertEqual(
            result["grade_only:capture_render"]["p50_seconds"], 1.2,
        )
        self.assertEqual(result["grade_only:grade_transform"]["p50_seconds"], 0.02)
        self.assertEqual(result["grade_only:tone_histogram"]["count"], 1)
        self.assertEqual(result["grade_only:appearance_distribution"]["p50_seconds"], 0.01)

    def test_validation_rejects_capture_or_missing_input_reuse(self):
        data = scenarios()
        validate_scenarios(data, 1)
        data[1]["samples"][0]["appearance_capture_jobs"] = 1
        with self.assertRaisesRegex(ValueError, "must not start appearance capture"):
            validate_scenarios(data, 1)
        data[1]["samples"][0]["appearance_capture_jobs"] = 0
        data[1]["samples"][0]["appearance_capture_tasks"] = 1
        with self.assertRaisesRegex(ValueError, "must not start appearance capture task"):
            validate_scenarios(data, 1)
        data[1]["samples"][0]["appearance_capture_tasks"] = 0
        data[1]["samples"][0]["source_recapture_tasks_after_edit"] = 1
        with self.assertRaisesRegex(ValueError, "must not recapture source pixels"):
            validate_scenarios(data, 1)
        data[1]["samples"][0]["source_recapture_tasks_after_edit"] = 0
        data[1]["samples"][0]["source_capture_jobs_after_edit"] = 1
        with self.assertRaisesRegex(ValueError, "must not launch source capture workers"):
            validate_scenarios(data, 1)

    def test_drag_counts_each_current_edit_and_reports_the_final_draw(self):
        result = summarize_drag(drag_stream(
            drag_edit(100), drag_edit(200, 210), drag_edit(300, 310, 315),
        ))
        self.assertEqual(result["requested_edits"], 3)
        self.assertEqual(result["current_publication_generations"], 2)
        self.assertEqual(result["current_draw_generations"], 1)
        self.assertEqual(result["lagging_draws"], 1)
        self.assertEqual(result["superseded_edit_count"], 1)
        self.assertEqual(result["first_current_draw_seconds"], 215e-9)
        self.assertEqual(result["last_edit_to_current_draw_seconds"], 15e-9)
        self.assertIsNone(result["inter_draw_gap_seconds"]["maximum"])

    def test_drag_cannot_finish_on_a_previous_draw_or_count_a_late_result(self):
        with self.assertRaisesRegex(ValueError, "final edit"):
            summarize_drag(drag_stream(drag_edit(100, 110, 120), drag_edit(200)))
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            summarize_drag(drag_stream(drag_edit(200, 210, 120)))
        with self.assertRaisesRegex(ValueError, "stale result"):
            summarize_drag(drag_stream(drag_edit(100, 110, 205), drag_edit(200, 210, 215)))

    def test_drag_requires_original_cached_pixels_throughout(self):
        for field in ("source_capture_job_count", "input_capture_tasks_without_cached_samples"):
            edit = drag_edit(100)
            edit[field] = 1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "reuse"):
                summarize_drag(drag_stream(edit, drag_edit(200, 210, 220)))

    def test_report_documents_cached_input_evaluation(self):
        report = {
            "completed": True,
            "blender": "test",
            "gpu": {"backend": "OPENGL", "renderer": "llvmpipe"},
            "profile": {"warmup_runs": 2, "measured_runs": 1},
            "scenarios": scenarios(),
            "continuous_drag": {
                "grade_only": summarize_drag(drag_stream(
                    drag_edit(100, 110, 120), drag_edit(200), drag_edit(300, 310, 315),
                )),
                "grade_with_dependent_stack": summarize_drag(drag_stream(
                    drag_edit(100), drag_edit(200, 210, 220),
                )),
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            write_report(directory, report)
            output = Path(directory)
            saved = json.loads((output / "report.json").read_text())
            markdown = (output / "report.md").read_text()
        self.assertEqual(
            saved["summary"]["grade_only:edit_to_appearance_draw_seconds"]["count"], 1,
        )
        self.assertIn("Grade transform of cached source pixels", markdown)
        self.assertIn("must not start an appearance capture", markdown)
        self.assertIn("task to current input publication", markdown)
        self.assertIn("## Continuous full-sample Tone drag", markdown)
        self.assertIn("| grade_only | 3 | 2 | 2 | 1 | 1 | 80000 |", markdown)
        self.assertIn("| n/a | 0 |", markdown)

    def test_profile_rejects_empty_iterations_warmup_or_timeout(self):
        validate_profile(10, 2, 600.)
        for profile in ((0, 2, 600.), (10, 0, 600.), (10, 2, 0.)):
            with self.subTest(profile=profile):
                with self.assertRaises(ValueError):
                    validate_profile(*profile)


if __name__ == "__main__":
    unittest.main()
