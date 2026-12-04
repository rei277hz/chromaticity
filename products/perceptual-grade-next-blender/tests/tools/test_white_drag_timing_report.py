import unittest

from tools.perceptual_grade.reports.white_drag_timing_report import summarize_session


def _palette(value):
    return [[value, value, value] for _ in range(9)]


def _case():
    milliseconds = 1_000_000

    def publication(stamp, signature):
        return {"time_ns": stamp * milliseconds, "signature": signature}

    def capture(stamp, value, request_id="drag"):
        return {"start_ns": stamp * milliseconds, "end_ns": (stamp + 5) * milliseconds,
                "request_id": request_id, "observed": _palette(value)}

    return {
        "version": "current", "pair": 1, "mode": "drag",
        "white_drag": {
            "request_id": "drag", "started_ns": 1_000 * milliseconds,
            "ended_ns": 2_000 * milliseconds, "release_ns": 2_040 * milliseconds,
            "initial_signature": "initial", "final_signature": "final",
            "palettes": {name: _palette(value) for name, value in
                         (("initial", 80), ("first", 120), ("skipped", 122),
                          ("next", 155), ("final", 180))},
            "input_events": [{}, {}, {}, {}],
            "accepted": [publication(1030, "first"), publication(1050, "skipped"),
                         publication(1350, "next"), publication(2025, "final")],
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
