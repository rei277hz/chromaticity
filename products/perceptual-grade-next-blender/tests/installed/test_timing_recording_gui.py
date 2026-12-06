"""Exercise timing recording through the installed extension in Shading."""

from importlib.resources import files
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
import zipfile

from tools.perceptual_grade.reports.preview_fps_source import write_calibration

from .gui_support import virtual_display


class TimingRecordingGuiTests(unittest.TestCase):
    def test_record_native_white_drag_and_save(self):
        resources = files("tests.perceptual_grade_blender")
        blender_root = Path(str(resources / "blender")).resolve()
        blender = next((path for path in (
            blender_root / "Blender.app/Contents/MacOS/Blender", blender_root / "blender"
        ) if path.is_file()), None)
        self.assertIsNotNone(blender, "Pinned native Blender artifact missing")
        runner = Path(str(resources / "timing_recording_runner.py")).resolve()
        fixture = Path(str(resources / "white_drag_timing_runner.py")).resolve()
        with tempfile.TemporaryDirectory(prefix="pg-timing-recording-") as directory:
            root = Path(directory)
            repository = root / "repository"
            package = repository / "perceptual_grade"
            package.mkdir(parents=True)
            with zipfile.ZipFile(str(resources / "extension.zip")) as archive:
                archive.extractall(package)
            source = write_calibration(root, 320, 180)
            env = {key: value for key, value in os.environ.items() if key not in {
                "PYTHONPATH", "PYTHONHOME", "BLENDER_USER_SCRIPTS",
                "BLENDER_SYSTEM_SCRIPTS", "BLENDER_SYSTEM_PYTHON",
            }}
            env.update(
                BLENDER_USER_CONFIG=str(root / "config"),
                BLENDER_USER_EXTENSIONS=str(root / "extensions"),
                OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", LP_NUM_THREADS="8",
            )
            with virtual_display(resources, root, env):
                process = subprocess.Popen([
                    str(blender), "--factory-startup", "--disable-autoexec", "--threads", "8",
                    "--enable-event-simulate", "--window-geometry", "0", "0", "1280", "960",
                    "--python-exit-code", "1", "--python", str(runner),
                    "--", str(repository), str(fixture), str(source), str(root),
                ], cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, start_new_session=True)
                try:
                    output, _ = process.communicate(timeout=200)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    output, _ = process.communicate(timeout=10)
                    self.fail("Installed timing recording test timed out\n" + output[-16000:])

            details = output[-16000:]
            status_path = root / "status.json"
            status = json.loads(status_path.read_text(encoding="utf8")) if status_path.exists() else {}
            self.assertEqual(process.returncode, 0, details)
            self.assertTrue(status.get("passed"), details + "\n" + json.dumps(status, indent=2))
            recording = self._recording(root / "drag.json", "user", details)
            events = recording["events"]
            stages = {event["stage"] for event in events}
            self.assertTrue({"white_drag_accept", "grade_request", "prepare_total", "grade_publication",
                             "viewport_draw", "scope_result_vectorscope"} <= stages, stages)
            accepted = next(event for event in events if event["stage"] == "white_drag_accept"
                            and event["source_xy"] == status["final_white"])
            request = next(event for event in events if event["stage"] == "grade_request"
                           and event["acceptance_sequence"] == accepted["sequence"])
            self.assertGreaterEqual(request["start_ns"], accepted["end_ns"], details)
            scope_result = next(event for event in events
                                if event["stage"] == "scope_result_vectorscope")
            self.assertGreater(scope_result["capture_width"], 0, details)
            self.assertGreater(scope_result["capture_height"], 0, details)
            publications = {event["sequence"]: event for event in events
                            if event["stage"] == "grade_publication"}
            self.assertTrue(any(event["signature"] == request["signature"]
                                and event["source_xy"] == accepted["source_xy"]
                                for event in publications.values()), details)
            for draw in (event for event in events if event["stage"] == "viewport_draw"):
                published = publications[draw["publication_sequence"]]
                self.assertEqual(draw["signature"], published["signature"], details)
                self.assertGreaterEqual(draw["start_ns"], published["end_ns"], details)
            canceled = self._recording(root / "cancel.json", "user", details)["events"]
            edits = [event for event in canceled if event["stage"] == "white_drag_accept"]
            self.assertEqual([event["source_xy"] for event in edits], [status["canceled_white"]], details)
            self.assertTrue(any(event["stage"] == "white_drag_cancel"
                                and event["gesture_token"] == edits[0]["gesture_token"]
                                for event in canceled), details)
            self._recording(root / "retry.json", "user", details)
            self._recording(root / "load.json", "file_load", details)
            self._recording(root / "disabled.json", "extension_disabled", details)

    def _recording(self, path, reason, details):
        self.assertTrue(path.is_file(), details)
        data = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(data["schema"], 1, details)
        self.assertEqual(data["stop_reason"], reason, details)
        self.assertEqual(data["dropped_events"], 0, details)
        self.assertTrue(data["environment"], details)
        return data


if __name__ == "__main__":
    unittest.main()
