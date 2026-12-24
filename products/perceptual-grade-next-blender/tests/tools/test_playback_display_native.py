"""Installed Grade playback must show intermediate colors and converge when stopped."""

from importlib.resources import files
import json
import unittest


class PlaybackDisplayNativeTests(unittest.TestCase):
    def test_visible_intermediate_frames_and_full_stopped_grade(self):
        for surface in ("shader", "compositor"):
            report_path = files(__package__.removesuffix(".tools")) / f"{surface}.json"
            report = json.loads(report_path.read_text(encoding="utf8"))
            self.assertTrue(report["completed"])
            for control in ("exposure", "input_midtones_ev"):
                with self.subTest(surface=surface, control=control):
                    playback = report["controls"][control]["playback"]
                    values = {frame["value"] for frame in playback["evaluated_frames"]}
                    self.assertGreater(len(values), 1)
                    displayed = {change["endpoint"] for change in playback["transitions"]}
                    self.assertGreater(len(displayed), 1, playback)
                    self.assertIn(playback["stopped_value"], values)
                    self.assertGreaterEqual(playback["stopped_capture"]["start_ns"],
                                            playback["ended_ns"])

    def test_material_preview_advances_with_or_without_the_gizmo(self):
        for scenario, gizmo in (("material", False), ("material_gizmo", True)):
            with self.subTest(scenario=scenario):
                report_path = files(__package__.removesuffix(".tools")) / f"{scenario}.json"
                report = json.loads(report_path.read_text(encoding="utf8"))
                self.assertTrue(report["completed"])
                self.assertEqual(report["fixture"]["viewport_shading"], "MATERIAL")
                self.assertEqual(report["gizmo"], gizmo)
                playback = report["material_playback"]
                started, stopped = playback["started_ns"], playback["ended_ns"]
                self.assertEqual(playback["interpolation"], "LINEAR")
                values = {frame["value"] for frame in playback["evaluated_frames"]}
                self.assertGreater(len(values), 4)
                self.assertGreaterEqual(len(playback["visible_changes"]), 2, playback)
                self.assertIn(playback["stopped_value"], values)
                self.assertTrue(playback["stopped_full"])
                self.assertGreaterEqual(playback["stopped_capture"]["start_ns"], stopped)
                for change in playback["visible_changes"]:
                    capture = change["capture"]
                    self.assertGreaterEqual(capture["start_ns"], started)
                    self.assertLessEqual(capture["end_ns"], stopped)
                    self.assertTrue(all(
                        abs(actual - expected) <= report["fixture"]["pixel_tolerance"]
                        for actual_pixel, expected_pixel in zip(
                            capture["observed"], change["expected"],
                        )
                        for actual, expected in zip(actual_pixel, expected_pixel)
                    ), change)
                captures = playback["capture_starts"]
                self.assertFalse(any(started <= stamp < stopped for stamp in captures))
                if not gizmo:
                    self.assertEqual(captures, [])
                    self.assertEqual(playback["plot_draws"], [])
                    continue
                self.assertTrue(any(stamp < started for stamp in captures))
                self.assertTrue(any(stamp >= stopped for stamp in captures))
                self.assertEqual(sum(stamp >= stopped for stamp in captures), 1, captures)
                draws = playback["plot_draws"]
                self.assertGreater(len({draw["histogram"] for draw in draws}), 1, draws)
                self.assertGreater(len({draw["appearance"] for draw in draws}), 1, draws)
                self.assertTrue(all(
                    draw["status"] == draw["appearance_status"] == "updating" for draw in draws
                ), draws)
                stopped_plots = playback["stopped_plots"]
                self.assertGreaterEqual(stopped_plots["time_ns"], stopped)
                self.assertEqual(stopped_plots["status"], "current")
                self.assertEqual(stopped_plots["appearance_status"], "current")
