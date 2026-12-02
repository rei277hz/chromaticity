import json
from pathlib import Path
import struct
import tempfile
import unittest

from tools.perceptual_grade.reports.preview_fps_timing_report import (
    DEMANDS, DISPLAY_SIZE, MODES, SIZES, SMOKE_SIZE, WARMUP_SECONDS, WINDOW_SECONDS,
    SPACE, WORKLOADS, decode_frame, summarize_report, write_report,
)


SECOND = 1_000_000_000
PALETTE_DIGITS = tuple((8 + 28 * digit,) * 3 for digit in range(8))
ENVIRONMENT = {
    "renderer": "llvmpipe (LLVM 19.1.7)", "gpu_backend": "OPENGL",
    "blender": "5.2.4", "blender_build": "build-hash", "cpu": "AMD EPYC",
}
GRADE_SETTINGS = {"linear": {"exposure": 0.25}, "tone": {"fit": 0.35}}


def _palette(workload):
    fixed = [40, 100, 160] if workload == "bypass" else [100, 40, 70]
    return [list(PALETTE_DIGITS) for _ in range(4)] + [[fixed]]


def _observed(frame, palette):
    digits = []
    while frame:
        digits.append(frame % 8)
        frame //= 8
    digits.extend([0] * (4 - len(digits)))
    return [palette[index][digit] for index, digit in enumerate(digits)] + [palette[4][0]]


def _case(width, height, mode, workload, fps, duration):
    playback_start = 10 * SECOND
    started = playback_start + WARMUP_SECONDS * SECOND
    ended = started + duration * SECOND
    palette = _palette(workload)
    timeline = []
    captures = []
    for frame in range(2, fps * (WARMUP_SECONDS + duration) + 1):
        time_ns = playback_start + (frame - 1) * SECOND // fps
        timeline.append({"frame": frame, "time_ns": time_ns})
        capture_start = time_ns
        capture_end = time_ns + 1_000_000
        if started <= capture_end <= ended:
            captures.append({"request_id": "sequence", "start_ns": capture_start, "end_ns": capture_end,
                             "observed": _observed(frame, palette)})
    precision = None
    if mode not in ("material", "rendered"):
        original = 1.0 + 2.0**-12
        half = struct.unpack("e", struct.pack("e", original))[0]
        precision = {
            "device": "CPU" if mode == "cpu_full" else "GPU",
            "precision": "AUTO" if mode == "gpu_half" else "FULL",
            "input": original, "observed": half if mode == "gpu_half" else original,
        }
    return {
        "width": width, "height": height, "mode": mode, "workload": workload, "fps": fps,
        "environment": dict(ENVIRONMENT), "preview_region": [0, 0, 1600, 900],
        "window_size": list(DISPLAY_SIZE), "source_identity": f"sequence-{width}x{height}",
        "grade_settings": GRADE_SETTINGS, "grade_muted": workload == "bypass",
        "working_space": SPACE,
        "precision_evidence": precision, "started_ns": started, "ended_ns": ended,
        "playback_started_ns": playback_start, "timeline": timeline,
        "captures": captures, "palette": palette,
        "calibration_capture": {
            "request_id": "sequence",
            "start_ns": playback_start - 2_000_000,
            "end_ns": playback_start - 1_000_000,
            "observed": _observed(1, palette),
        },
    }


def fixture(profile="smoke"):
    sizes, modes, demands = ((SIZES, MODES, DEMANDS) if profile == "full"
                             else ((SMOKE_SIZE,), MODES, (30,)))
    duration = WINDOW_SECONDS[profile]
    cases = [
        _case(width, height, mode, workload, fps, duration)
        for width, height in sizes for mode in modes for fps in demands for workload in WORKLOADS
    ]
    return {
        "schema": 1, "profile": profile, "run_id": "preview-test",
        "worker_image": "sha256:worker", "extension_sha256": "e" * 64,
        "threads_requested": 16, "cases": cases,
    }


class PreviewFpsTimingReportTests(unittest.TestCase):
    def test_full_profile_covers_all_sizes_modes_demands_and_workloads(self):
        report = fixture("full")
        self.assertEqual(len(report["cases"]), 40)
        rows = summarize_report(report)
        self.assertEqual(len(rows), 20)
        self.assertEqual({(row["width"], row["height"]) for row in rows}, set(SIZES))
        self.assertEqual({row["mode"] for row in rows}, set(MODES))
        self.assertEqual({row["fps"] for row in rows}, set(DEMANDS))

    def test_complete_smoke_matrix_reports_distinct_displayed_frames(self):
        report = fixture()
        rows = summarize_report(report)
        self.assertEqual(len(rows), len(MODES))
        row = next(row for row in rows if row["mode"] == "material")
        self.assertEqual(row["bypass"]["delivered_fps"], 30.)
        self.assertEqual(row["grade"]["delivered_fps"], 30.)
        self.assertEqual(row["grade"]["timeline_fps"], 30.)
        self.assertEqual(row["grade"]["unobserved_timeline_frames"], 0)
        self.assertFalse(row["grade"]["sampling_limited"])
        self.assertEqual(row["preview_region"], [0, 0, 1600, 900])

        with tempfile.TemporaryDirectory() as directory:
            write_report(directory, report)
            saved = json.loads((Path(directory) / "report.json").read_text())
            markdown = (Path(directory) / "report.md").read_text()
        self.assertEqual(len(saved["summary"]), len(rows))
        self.assertIn("Material Preview", markdown)
        self.assertIn("Compositor Viewer GPU Auto", markdown)
        self.assertIn("Viewer in the Image Editor", markdown)
        self.assertIn("Bypassed FPS", markdown)
        self.assertIn("sampling gap", markdown)

    def test_rejects_duplicate_and_missing_cases(self):
        report = fixture()
        report["cases"].append(report["cases"][0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize_report(report)
        report["cases"].pop()
        report["cases"].pop()
        with self.assertRaisesRegex(ValueError, "Missing preview cases"):
            summarize_report(report)

    def test_frame_decoder_requires_unique_valid_palette_matches(self):
        report = fixture()
        case = report["cases"][0]
        self.assertEqual(decode_frame(_observed(173, case["palette"]), case["palette"]), 173)
        bad = _observed(173, case["palette"])
        bad[0] = [255, 255, 255]
        self.assertIsNone(decode_frame(bad, case["palette"]))
        case["palette"][0][1] = list(case["palette"][0][0])
        with self.assertRaisesRegex(ValueError, "overlap"):
            summarize_report(report)

    def test_unissued_and_unobserved_frames_are_not_counted_as_delivered(self):
        report = fixture("full")
        case = next(case for case in report["cases"]
                    if case["mode"] == "rendered" and case["workload"] == "grade" and case["fps"] == 30)
        case["captures"][0]["observed"] = _observed(500, case["palette"])
        row = next(row for row in summarize_report(report)
                   if row["mode"] == "rendered" and row["fps"] == 30)
        self.assertEqual(row["grade"]["unissued_captures"], 1)
        self.assertAlmostEqual(row["grade"]["delivered_fps"], 29.966666666666665)
        self.assertEqual(row["grade"]["unobserved_timeline_frames"], 1)

    def test_static_preview_can_report_zero_deliveries(self):
        report = fixture("full")
        case = report["cases"][0]
        case["timeline"].clear()
        for capture in case["captures"]:
            capture["observed"] = _observed(1, case["palette"])
        metrics = summarize_report(report)[0]["bypass"]
        self.assertEqual(metrics["delivered_fps"], 0.)
        self.assertEqual(metrics["timeline_skips"], 0)
        self.assertEqual(metrics["repeated_captures"], len(case["captures"]))
        self.assertIsNone(metrics["visible_frame_intervals"])

    def test_sparse_capture_marks_the_measurement_sampling_limited(self):
        report = fixture()
        case = report["cases"][0]
        case["captures"].pop(1)
        metrics = summarize_report(report)[0]["bypass"]
        self.assertTrue(metrics["sampling_limited"])
        self.assertEqual(metrics["unobserved_timeline_frames"], 1)

    def test_only_sequence_request_captures_count_toward_preview_fps(self):
        report = fixture()
        case = report["cases"][0]
        case["captures"][1]["request_id"] = "other"
        case["calibration_capture"]["request_id"] = "other"
        with self.assertRaisesRegex(ValueError, "frame 1"):
            summarize_report(report)
        case["calibration_capture"]["request_id"] = "sequence"
        metrics = summarize_report(report)[0]["bypass"]
        self.assertEqual(metrics["capture_count"], len(case["captures"]) - 1)
        self.assertEqual(metrics["delivered_fps"], 29.75)

    def test_timeline_to_confirmed_frame_delay_uses_issued_frame_times(self):
        metrics = summarize_report(fixture())[0]["bypass"]
        self.assertEqual(metrics["timeline_to_confirmed_frame"], {
            "count": 120, "p50_seconds": .001, "p95_seconds": .001, "maximum_seconds": .001,
        })

    def test_rejects_invalid_window_calibration_and_pairing(self):
        for mutation in (
            lambda case: case.update(ended_ns=case["ended_ns"] - 1),
            lambda case: case.update(started_ns=case["playback_started_ns"] + SECOND),
            lambda case: case.update(precision_evidence={"device": "GPU", "precision": "FULL"}),
            lambda case: case.update(source_identity="different-sequence"),
            lambda case: case.update(grade_settings=None),
            lambda case: case.update(grade_settings={"linear": {"exposure": -1.0}}),
            lambda case: case.update(grade_muted=True),
            lambda case: case.update(preview_region=[0, 0, DISPLAY_SIZE[0] + 1, 900]),
        ):
            with self.subTest(mutation=mutation):
                report = fixture()
                selected = next(case for case in report["cases"] if case["workload"] == "grade")
                mutation(selected)
                with self.assertRaises(ValueError):
                    summarize_report(report)
        report = fixture()
        report["cases"][0]["calibration_capture"]["observed"] = _observed(
            2, report["cases"][0]["palette"])
        with self.assertRaisesRegex(ValueError, "frame 1"):
            summarize_report(report)


if __name__ == "__main__":
    unittest.main()
