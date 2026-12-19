import json
from pathlib import Path
import tempfile
import unittest

from tools.perceptual_grade.reports.white_drag_timing_report import (
    session_plan, summarize_session, write_report,
)


def _palette(value):
    return [[value, value, value] for _ in range(9)]


def _case(mode="drag"):
    milliseconds = 1_000_000

    def publication(stamp, signature):
        return {"time_ns": stamp * milliseconds, "signature": signature}

    def capture(stamp, value, request_id="drag"):
        return {"start_ns": stamp * milliseconds, "end_ns": (stamp + 5) * milliseconds,
                "request_id": request_id, "observed": _palette(value)}

    accepted = [publication(1030, "first"), publication(1050, "skipped"),
                publication(1350, "next"), publication(2025, "final")]
    for index, event in enumerate(accepted):
        event["xy"] = [.3 + .01 * index, .32]
    return {
        "completed": True, "trial": 1, "mode": mode,
        "white_drag": {
            "scope_open": mode != "replay",
            "request_id": "drag", "started_ns": 1_000 * milliseconds,
            "ended_ns": 2_000 * milliseconds, "release_ns": 2_040 * milliseconds,
            "initial_signature": "initial", "final_signature": "final",
            "palettes": {name: _palette(value) for name, value in
                         (("initial", 80), ("first", 120), ("skipped", 122),
                          ("next", 155), ("final", 180))},
            "input_events": [{"requested_ns": min(event["time_ns"], 2000 * milliseconds),
                              "xy": event["xy"]} for event in accepted],
            "accepted": accepted,
            "published": [publication(1040, "first"), publication(1060, "skipped"),
                          publication(1370, "next"), publication(2030, "final")],
        },
        "captures": [
            capture(985, 80), capture(1038, 120), capture(1044, 120),
            capture(1064, 121), capture(1074, 120), capture(1079, 155, "calibration"),
            capture(1374, 155), capture(1380, 120), capture(2035, 180),
            capture(2045, 180),
        ],
    }


def _report(sessions):
    report = {
        "schema": 2, "profile": "smoke", "run_id": "fixture",
        "extension": {"revision": "fixture", "sha256": "0" * 64},
        "source": {"dimensions": [3840, 2160]},
        "workload": {"drag_sessions": 1, "trace_sessions": 1, "replay_pairs": 1},
        "errors": [], "sessions": sessions,
    }
    rows = []
    trajectory = None
    for session in sessions:
        row = summarize_session(session, trajectory=trajectory)
        rows.append(row)
        if row["mode"] == "trace":
            trajectory = row.get("trajectory")
    with tempfile.TemporaryDirectory() as directory:
        write_report(report, rows, directory)
        return (json.loads((Path(directory) / "report.json").read_text()),
                (Path(directory) / "report.md").read_text())


class WhiteDragTimingReportTest(unittest.TestCase):
    def test_only_counts_advancing_preview_pixels_with_current_publications(self):
        summary = summarize_session(_case())
        self.assertTrue(summary["valid"], summary["quality"])
        self.assertEqual(summary["fps"], 2)
        self.assertAlmostEqual(summary["interval_fps"], 1000 / 330)
        self.assertEqual([row["signature"] for row in summary["deliveries"]], ["first", "next"])
        self.assertEqual(summary["preview_gap_ms"]["p95"], 330)
        self.assertEqual(summary["ambiguous_captures"], 1)
        self.assertEqual(summary["published_but_unseen"], 1)
        self.assertEqual(summary["release_to_final_preview_ms"], 10)

    def test_pixels_must_change_even_if_a_new_signature_begins_matching(self):
        session = _case()
        captures = session["captures"]
        captures[2]["observed"] = _palette(122)
        captures[3]["observed"] = _palette(122)
        summary = summarize_session(session)
        self.assertEqual([row["signature"] for row in summary["deliveries"]], ["first", "next"])

    def test_final_pixels_must_be_observed_after_release(self):
        session = _case()
        session["captures"].pop()
        summary = summarize_session(session)
        self.assertFalse(summary["valid"])
        self.assertIsNone(summary["release_to_final_preview_ms"])

    def test_alternates_gizmo_order_only_for_paired_replays(self):
        self.assertEqual(list(session_plan(2, 2)), [
            ("drag", 1), ("drag", 2), ("trace", 1), ("trace", 2),
            ("replay_scope", 1), ("replay", 1), ("replay", 2), ("replay_scope", 2),
        ])

    def test_matched_replay_uses_native_trace_and_reports_open_minus_closed(self):
        sessions = [_case(mode) for mode, _ in session_plan(1, 1)]
        sessions[2]["captures"] = [capture for capture in sessions[2]["captures"]
                                   if capture["start_ns"] != 1_374_000_000]
        report, markdown = _report(sessions)
        self.assertTrue(report["completed"])
        summary = report["summary"]
        self.assertEqual([entry["offset_ns"] for entry in summary["sessions"][1]["trajectory"]],
                         [30_000_000, 50_000_000, 350_000_000, 1_000_000_000])
        self.assertEqual(summary["modes"]["drag"]["fps"]["p50"], 2.)
        self.assertEqual(summary["modes"]["replay_scope"]["fps"]["p50"], 1.)
        self.assertEqual(summary["replay_deltas"]["delta_fps"]["p50"], -1.)
        self.assertIsNone(summary["comparisons"][0]["delta_interval_fps"])
        self.assertIn("Gizmo overhead", markdown)
        self.assertIn("Release to final pixels", markdown)

    def test_incomplete_trace_cannot_supply_a_trajectory(self):
        for failure in ("missing_final", "no_drag_edits", "failed_session", "missing_pixels"):
            with self.subTest(failure=failure):
                session = _case("trace")
                accepted = session["white_drag"]["accepted"]
                if failure == "missing_final":
                    accepted.pop()
                elif failure == "no_drag_edits":
                    del accepted[:-1]
                elif failure == "failed_session":
                    session["completed"] = False
                else:
                    session["captures"].pop()
                row = summarize_session(session)
                self.assertFalse(row["valid"])
                self.assertNotIn("trajectory", row)
                report, markdown = _report([_case(), session])
                self.assertFalse(report["completed"])
                self.assertIn("Incomplete", markdown)
                self.assertIn(row["quality"][0], markdown)

    def test_unmatched_replays_cannot_establish_overhead(self):
        for failure in ("missed_request", "different_white", "wrong_visibility",
                        "different_viewport", "missing_final_pixels", "missing_session"):
            with self.subTest(failure=failure):
                sessions = [_case(mode) for mode, _ in session_plan(1, 1)]
                replay = sessions[-1]["white_drag"]
                if failure == "missed_request":
                    replay["input_events"].pop(1)
                elif failure == "different_white":
                    replay["accepted"][0]["xy"] = [.1, .3]
                elif failure == "wrong_visibility":
                    replay["scope_open"] = True
                elif failure == "different_viewport":
                    replay["viewport_region"] = [5, 5, 640, 480]
                elif failure == "missing_final_pixels":
                    sessions[-1]["captures"].pop()
                else:
                    sessions.pop()
                report, _ = _report(sessions)
                self.assertFalse(report["completed"])
                self.assertTrue(report["errors"])
                self.assertEqual(report["summary"]["replay_deltas"]["count"], 0)
                self.assertIsNone(report["summary"]["comparisons"][0]["delta_fps"])
