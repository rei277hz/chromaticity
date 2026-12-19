import json
from pathlib import Path
import struct
import tempfile
import unittest

from tools.perceptual_grade.reports.preview_fps_timing_report import (
    BANK_EXCLUDED_COMPONENTS, BANK_INCLUDED_COMPONENTS, BANK_ROLES, DEMANDS,
    DISPLAY_SIZE, MODES, PROFILE_CASES, REPORT_SCHEMA, SIZES, WARMUP_SECONDS, WINDOW_SECONDS,
    SPACE, WORKLOADS, decode_frame, summarize_report, write_report,
)


SECOND = 1_000_000_000
PALETTE_DIGITS = tuple((8 + 28 * digit,) * 3 for digit in range(8))
ENVIRONMENT = {
    "renderer": "llvmpipe (LLVM 19.1.7)", "gpu_backend": "OPENGL",
    "blender": "5.2.5", "blender_build": "build-hash", "cpu": "AMD EPYC",
}
GRADE_SETTINGS = {
    "linear": {
        "exposure": 0.25, "source_xy": [0.3127, 0.329],
        "balance": [0., 0.], "spread": [0., 0.], "heading": [0., 0.],
        "matrix": None,
    },
    "tone": {
        "input_nits": [0.02, 1., 250.], "fit": 0,
        "peak_nits": 1000, "reference_nits": 203.,
        "black_compression_nits": 0.,
    },
    "warp": {
        "exposure_stops": [0.] * 6, "radial_spread": [0.] * 6,
"half_influence_saturation": .25,
        "radial_hue_offset": [0.] * 6, "perpendicular_spread": [0.] * 6,
        "perpendicular_hue_offset": [0.] * 6,
    },
    "adaptance": {
        "targets": [[0., 0.]] * 4, "half_influence_saturation": .25,
    },
    "appearance": {
        "saturation_contrast": 1., "saturation_pivot": .5,
        "shadow_chroma": 0., "highlight_chroma": 0.,
        "tone_crossover": .45, "tone_crossover_width": 1.,
    },
    "output": {"limit_to_gamut": True, "magenta_threshold": .8, "magenta_limit": 1., "yellow_threshold": .8, "yellow_limit": 1., "cyan_threshold": .8, "cyan_limit": 1., "roll_off": 1.2},
    "space": SPACE,
}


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


def _bank_settings_sample(index):
    offset = float(index)
    return {
        "linear": {
            "exposure": float(index - 2), "source_xy": [0.3127, 0.329],
            "balance": [0., 0.], "spread": [0., 0.], "heading": [0., 0.],
            "matrix": None,
        },
        "tone": {
            "input_nits": [0.02 + index * 0.01, 1. + index, 250. + index * 100.],
            "fit": (-1, 0, 0, 1, 1)[index],
            "peak_nits": (500, 1000, 2000, 4000, 1000)[index],
            "reference_nits": 203.,
            "black_compression_nits": float(index),
        },
        "warp": {
            "exposure_stops": [offset / 10.] * 6,
            "half_influence_saturation": .25,
            "radial_spread": [offset] * 6,
            "radial_hue_offset": [offset] * 6,
            "perpendicular_spread": [offset] * 6,
            "perpendicular_hue_offset": [offset] * 6,
        },
        "adaptance": {
            "targets": [[offset, -offset] for _ in range(4)],
            "half_influence_saturation": 0.1 + index * 0.1,
        },
        "appearance": {
            "saturation_contrast": .8 + index * .1,
            "saturation_pivot": .5, "shadow_chroma": 0., "highlight_chroma": 0.,
            "tone_crossover": .45, "tone_crossover_width": 1.,
        },
        "output": {"limit_to_gamut": index % 2 == 0, "magenta_threshold": .8, "magenta_limit": 1., "yellow_threshold": .8, "yellow_limit": 1., "cyan_threshold": .8, "cyan_limit": 1., "roll_off": 1.2},
        "space": SPACE,
    }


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
    sizes, modes, demands = PROFILE_CASES[profile]
    duration = WINDOW_SECONDS[profile]
    cases = [
        _case(width, height, mode, workload, fps, duration)
        for width, height in sizes for mode in modes for fps in demands for workload in WORKLOADS
    ]
    return {
        "schema": REPORT_SCHEMA, "profile": profile, "run_id": "preview-test",
        "worker_image": "sha256:worker", "extension_sha256": "e" * 64,
        "threads_requested": 16, "cases": cases,
        "bank_preparation": {
            "grade_settings": GRADE_SETTINGS,
            "samples_seconds": [0.001] * 5,
            "sample_settings": [_bank_settings_sample(index) for index in range(5)],
            "sample_signatures": [format(index + 1, "x") * 64 for index in range(5)],
            "sample_count": 5,
            "roles": list(BANK_ROLES),
            "included_components": list(BANK_INCLUDED_COMPONENTS),
            "excluded_components": list(BANK_EXCLUDED_COMPONENTS),
            "candidate_bank": 1,
            "active_bank": 0,
        },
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

    def test_focused_profile_covers_4k_compositor_cpu_and_gpu_full(self):
        report = fixture("focused")
        self.assertEqual(len(report["cases"]), 8)
        rows = summarize_report(report)
        self.assertEqual(len(rows), 4)
        self.assertEqual({(row["width"], row["height"]) for row in rows}, {(3840, 2160)})
        self.assertEqual({row["mode"] for row in rows}, {"cpu_full", "gpu_full"})
        self.assertEqual({row["fps"] for row in rows}, set(DEMANDS))
        self.assertTrue(all(row["grade"]["duration_seconds"] == 30 for row in rows))

    def test_focused_profile_writes_report_without_bank_preparation(self):
        report = fixture("focused")
        del report["bank_preparation"]
        with tempfile.TemporaryDirectory() as directory:
            write_report(directory, report)
            saved = json.loads((Path(directory) / "report.json").read_text())
            markdown = (Path(directory) / "report.md").read_text()
        self.assertEqual(len(saved["summary"]), 4)
        self.assertIsNone(saved["bank_preparation_summary"])
        for row in saved["summary"]:
            self.assertIsNone(row["bank_preparation_fps"])
            self.assertIsNone(row["minimum_bank_preparation_fps"])
            self.assertIsNone(row["bank_preparation_passed"])
        self.assertNotIn("Rate requirement", markdown)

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
        self.assertIn("inactive-bank preparation", markdown)
        self.assertEqual(saved["bank_preparation_summary"]["derived_fps"], 1000.)
        self.assertEqual(saved["bank_preparation_summary"]["unique_settings"], 5)
        self.assertTrue(saved["bank_preparation_summary"]["passed"])
        self.assertIn("Rate requirement: PASS", markdown)
        self.assertTrue(all(item["passed"] for item in
                            saved["bank_preparation_summary"]["comparisons"]))

    def test_bank_preparation_fps_must_reach_half_of_each_grade_row(self):
        report = fixture("full")
        report["bank_preparation"]["samples_seconds"] = [1. / 30.] * 5
        rows = summarize_report(report)
        self.assertEqual(len(rows), 20)
        self.assertTrue(all(row["bank_preparation_passed"] for row in rows
                            if row["fps"] == 30))
        self.assertTrue(all(row["bank_preparation_passed"] for row in rows
                            if row["fps"] == 60))

        report["bank_preparation"]["samples_seconds"] = [1. / 20.] * 5
        rows = summarize_report(report)
        self.assertTrue(all(row["bank_preparation_passed"] for row in rows
                            if row["fps"] == 30))
        self.assertTrue(all(not row["bank_preparation_passed"] for row in rows
                            if row["fps"] == 60))

    def test_failed_bank_preparation_rate_still_writes_complete_report(self):
        report = fixture()
        report["bank_preparation"]["samples_seconds"] = [1. / 14.] * 5
        with tempfile.TemporaryDirectory() as directory:
            write_report(directory, report)
            saved = json.loads((Path(directory) / "report.json").read_text())
            markdown = (Path(directory) / "report.md").read_text()
        self.assertFalse(saved["bank_preparation_summary"]["passed"])
        self.assertTrue(all(not row["bank_preparation_passed"] for row in saved["summary"]))
        self.assertIn("Rate requirement: FAIL", markdown)
        self.assertIn("| FAIL |", markdown)

    def test_bank_preparation_uses_p95_duration(self):
        report = fixture()
        report["bank_preparation"]["samples_seconds"] = [0.001] * 4 + [0.07]
        self.assertFalse(summarize_report(report)[0]["bank_preparation_passed"])

    def test_bank_preparation_samples_and_receipts_are_required(self):
        mutations = (
            lambda data: data.pop("bank_preparation"),
            lambda data: data["bank_preparation"].update(samples_seconds=[]),
            lambda data: data["bank_preparation"].pop("sample_settings"),
            lambda data: data["bank_preparation"].pop("sample_signatures"),
            lambda data: data["bank_preparation"].update(
                sample_settings=[_bank_settings_sample(0)] * 5),
            lambda data: data["bank_preparation"]["sample_settings"][0]["tone"].pop("fit"),
            lambda data: data["bank_preparation"]["sample_settings"][0]["warp"][
                "exposure_stops"].pop(),
            lambda data: data["bank_preparation"]["sample_settings"][0]["warp"].pop("exposure_stops"),
            lambda data: data["bank_preparation"]["sample_settings"][0]["output"].update(limit_to_gamut=1),
            lambda data: data["bank_preparation"].update(sample_signatures=["a" * 64] * 5),
            lambda data: data["bank_preparation"].update(samples_seconds=[0.]),
            lambda data: data["bank_preparation"].update(samples_seconds=[-0.1]),
            lambda data: data["bank_preparation"].update(samples_seconds=[1e-320] * 5),
            lambda data: data["bank_preparation"].update(samples_seconds=[float("nan")]),
            lambda data: data["bank_preparation"].update(samples_seconds=[True]),
            lambda data: data["bank_preparation"].update(roles=[]),
            lambda data: data["bank_preparation"].update(candidate_bank=0),
            lambda data: data["bank_preparation"].update(included_components=["preparation"]),
            lambda data: data["bank_preparation"].update(excluded_components=[]),
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                report = fixture()
                mutation(report)
                with self.assertRaises(ValueError):
                    summarize_report(report)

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
        report["schema"] = 2
        with self.assertRaises(ValueError):
            summarize_report(report)
        report = fixture()
        report["cases"][0]["calibration_capture"]["observed"] = _observed(
            2, report["cases"][0]["palette"])
        with self.assertRaisesRegex(ValueError, "frame 1"):
            summarize_report(report)


if __name__ == "__main__":
    unittest.main()
