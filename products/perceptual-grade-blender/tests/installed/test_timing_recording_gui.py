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
                progress = root / "progress.json"
                try:
                    # Includes shader compilation, native GUI edits, two renders,
                    # the 180 s branch probe and four interrupted probes.
                    output, _ = process.communicate(timeout=420)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    output, _ = process.communicate(timeout=10)
                    self.fail("Installed timing recording test timed out\n" + output[-16000:]
                              + "\n" + (progress.read_text() if progress.exists() else "No progress"))

            details = output[-16000:]
            if progress.exists():
                details += "\n" + progress.read_text(encoding="utf8")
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
            load_probe = self._recording(
                root / "load.json", "file_load", details,
                recording_type="compositor_branch_probe",
            )
            disabled_probe = self._recording(
                root / "disabled.json", "extension_disabled", details,
                recording_type="compositor_branch_probe",
            )
            for forced_probe in (load_probe, disabled_probe):
                restoration = next(event for event in forced_probe["events"]
                                   if event["stage"] == "probe_restoration")
                self.assertEqual(restoration["errors"], [], details)
                self.assertTrue(any(
                    event["stage"] == "compositor_probe_finished"
                    and event.get("forced_cleanup") for event in forced_probe["events"]
                ), details)
            self._assert_compositor_recording(
                root / "compositor-live.json", use_bake=False, details=details,
            )
            self._assert_compositor_recording(
                root / "compositor-baked.json", use_bake=True, details=details,
            )
            probe = self._recording(root / "compositor-probe.json", "probe_complete", details,
                                    recording_type="compositor_branch_probe")
            self.assertEqual(len(probe["probe_summary"]["phases"]), 12, details)
            self.assertEqual(set(probe["probe_summary"]["conditions"]), {
                "live_connected", "live_isolated", "baked_connected", "baked_isolated",
            }, details)
            self.assertTrue(all(phase["outcome"] == "completed"
                                and phase["observed_warmup_frames"] == 5
                                and phase["observed_measured_frames"] == 30
                                for phase in probe["probe_summary"]["phases"].values()), details)
            self.assertTrue(all(summary["measured_playback_frame_count"] == 90
                                and summary["measured_frame_interval"]["count"] > 0
                                for summary in probe["probe_summary"]["conditions"].values()),
                            json.dumps(probe["probe_summary"]["conditions"], indent=2,
                                       sort_keys=True) + "\n" + details[-2500:])
            observers = [event for event in probe["events"]
                         if event["stage"] == "compositor_depsgraph_observer"]
            self.assertTrue(observers, details)
            self.assertTrue(all(event["call_site"] == "depsgraph_update_post"
                                and event["end_ns"] >= event["start_ns"]
                                for event in observers), details)
            self.assertTrue(all(any(event.get("probe_condition") == condition
                                    for event in observers)
                                for condition in probe["probe_summary"]["conditions"]), details)
            phases = sorted(probe["probe_summary"]["phases"].values(),
                            key=lambda phase: phase["phase_id"])
            self.assertEqual(
                [[phase["condition"] for phase in phases[offset:offset + 4]]
                 for offset in (0, 4, 8)],
                [
                    ["live_connected", "live_isolated", "baked_connected", "baked_isolated"],
                    ["live_isolated", "baked_connected", "baked_isolated", "live_connected"],
                    ["baked_connected", "baked_isolated", "live_connected", "live_isolated"],
                ], details,
            )
            phase_graphs = [event for event in probe["events"]
                            if event["stage"] == "compositor_graph_snapshot"
                            and event["reason"] == "probe_phase"]
            self.assertEqual(len(phase_graphs), 12, details)
            for phase, snapshot in zip(phases, phase_graphs):
                self.assertEqual(snapshot["probe_phase_id"], phase["phase_id"], details)
                self.assertEqual(snapshot["probe_condition"], phase["condition"], details)
                graph_nodes, graph_trees = self._flatten_graph(snapshot["trees"])
                self.assertTrue(any(node["type"] == "PGCompositorGrade"
                                    for node in graph_nodes), details)
                selector_trees = [
                    tree for tree in graph_trees
                    if any(node.get("bake_role", {}).get("marker")
                           == "_pg_bake_selector"
                           and node.get("bake_role", {}).get("value") == "Color"
                           for node in tree.get("nodes", []))
                ]
                self.assertEqual(len(selector_trees), 1, details)
                selector_tree = selector_trees[0]
                selector = next(node for node in selector_tree["nodes"]
                                if node.get("bake_role", {}).get("marker")
                                == "_pg_bake_selector"
                                and node.get("bake_role", {}).get("value") == "Color")
                connected_inputs = {
                    link[3] for link in selector_tree.get("links", [])
                    if link[2] == selector["name"]
                }
                if phase["disconnect_branch"] == "baked":
                    self.assertIn("Off", connected_inputs, details)
                    self.assertNotIn("On", connected_inputs, details)
                elif phase["disconnect_branch"] == "live":
                    self.assertNotIn("Off", connected_inputs, details)
                    self.assertIn("On", connected_inputs, details)
                else:
                    self.assertTrue({"Off", "On"} <= connected_inputs, details)
                images = [node["image"] for node in graph_nodes if "image" in node]
                self.assertTrue(any(image["name"] and image["filepath"]
                                    for image in images), details)
            initial_graph = next(event for event in probe["events"]
                                 if event["stage"] == "compositor_graph_snapshot")
            graph_nodes = [node for tree in initial_graph["trees"]
                           for node in tree.get("nodes", [])]
            self.assertTrue(any(node["type"] == "PGCompositorGrade" for node in graph_nodes), details)
            self.assertTrue(any(event["stage"] == "probe_phase_started"
                                for event in probe["events"]), details)
            canceled_probe = self._recording(root / "compositor-probe-canceled.json",
                                             "user", details,
                                             recording_type="compositor_branch_probe")
            canceled_phases = canceled_probe["probe_summary"]["phases"].values()
            self.assertTrue(canceled_phases, details)
            self.assertTrue(all(phase["outcome"] == "user"
                                and phase["observed_measured_frames"] < 30
                                for phase in canceled_phases), details)

    def _recording(self, path, reason, details, *, recording_type="shader_grade_drag"):
        self.assertTrue(path.is_file(), details)
        data = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(data["schema_version"], 2, details)
        self.assertEqual(data["recording_type"], recording_type, details)
        probe_errors = [event for event in data["events"]
                        if event["stage"] == "probe_error"]
        self.assertEqual(data["stop_reason"], reason,
                         "Probe errors: "
                         + json.dumps(probe_errors, indent=2, sort_keys=True)
                         + "\nBlender output:\n" + details[-4000:])
        self.assertEqual(data["dropped_events"], 0, details)
        self.assertTrue(data["environment"], details)
        return data

    def _assert_compositor_recording(self, path, *, use_bake, details):
        self.assertTrue(path.is_file(), details)
        data = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(data["schema_version"], 2, details)
        self.assertEqual(data["recording_type"], "compositor_playback", details)
        self.assertEqual(data["dropped_events"], 0, details)
        events = data["events"]
        snapshots = [event for event in events
                     if event["stage"] == "compositor_graph_snapshot"]
        self.assertTrue(snapshots, details)
        self.assertTrue(snapshots[0]["trees"], details)
        frames = [event for event in events if event["stage"] == "playback_frame"]
        self.assertGreaterEqual(len(frames), 2, details)
        self.assertTrue(any(event["playback"] for event in frames), details)
        self.assertTrue(any(event["stage"] == "playback_started" for event in events), details)
        self.assertTrue(any(event["stage"] == "frame_reconciliation" for event in events), details)
        self.assertTrue(any(event["stage"] == "grade_refresh" for event in events), details)
        self.assertTrue(any(event["stage"] == "bake_reconciliation" for event in events), details)
        self.assertTrue(any(event["stage"] == "bake_routes_observe"
                            and event.get("call_site") for event in events), details)
        interval_frames = [event for event in frames if event["frame_interval_ns"] is not None]
        self.assertTrue(interval_frames, details)
        self.assertTrue(all(event["residual_ns"] >= 0
                            and event["addon_busy_ns"] <= event["frame_interval_ns"]
                            for event in interval_frames), details)
        starts = {event["evaluation_id"]: event
                  for event in events if event["stage"] == "compositor_evaluation_started"}
        evaluations = [event for event in events if event["stage"] == "compositor_evaluation"]
        self.assertTrue(evaluations, details)
        self.assertTrue(all(
            event.get("pair_status") == "unmatched_finish"
            or (event.get("evaluation_id") in starts
                and event["start_context"]["frame"] is not None
                and "use_bake" in event["start_context"]
                and "finish_context" in event)
            for event in evaluations
        ), details)
        self.assertTrue(all(event["use_bake"] is use_bake for event in frames), details)
        if use_bake:
            self.assertTrue(all(event["wrapper_present"] and event["wrapper_switch_on"]
                                and event["wrapper_reader_matches_bake_image"]
                                for event in frames), details)

    def _flatten_graph(self, trees):
        nodes = []
        nested_trees = []
        for tree in trees:
            nodes.extend(tree.get("nodes", []))
            nested_trees.append(tree)
            nested = [node["group"] for node in tree.get("nodes", [])
                      if isinstance(node.get("group"), dict)]
            nested_nodes, child_trees = self._flatten_graph(nested)
            nodes.extend(nested_nodes)
            nested_trees.extend(child_trees)
        return nodes, nested_trees


if __name__ == "__main__":
    unittest.main()
