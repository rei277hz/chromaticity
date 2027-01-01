"""Exercise the packaged asyncio coordinator without importing Blender."""

import asyncio
from concurrent.futures import CancelledError
import importlib
from importlib.resources import files
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile


class PolledJob:
    def __init__(self, steps):
        self.steps = iter(steps)

    def advance(self):
        return next(self.steps)

    def close(self):
        pass


class PreparationRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="grade-runtime-")
        root = Path(cls.directory.name)
        package = root / "grade_runtime_test"
        package.mkdir()
        resource = files("tests.perceptual_grade_blender") / "extension.zip"
        with zipfile.ZipFile(resource) as archive:
            archive.extractall(package)
        sys.path.insert(0, str(root))
        cls.runtime_module = importlib.import_module("grade_runtime_test.runtime.preparation")
        cls.scheduler_module = importlib.import_module("grade_runtime_test.runtime.scheduler")
        cls.timing_module = importlib.import_module("grade_runtime_test.runtime.timing_recording")
        cls.probe_module = importlib.import_module("grade_runtime_test.runtime.compositor_probe")
        cls.probe = importlib.import_module("grade_runtime_test.policy.compositor_probe")
        cls.polling_module = importlib.import_module(
            "grade_runtime_test.features.grade.preparation_polling"
        )

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(cls.directory.name)
        for name in tuple(sys.modules):
            if name == "grade_runtime_test" or name.startswith("grade_runtime_test."):
                del sys.modules[name]
        cls.directory.cleanup()

    def runtime(self, prepare=None, **kwargs):
        runtime = self.runtime_module.PreparationRuntime(**kwargs)
        self.addCleanup(runtime.close)
        if prepare is not None:
            async def prepare_async(payload):
                return await asyncio.to_thread(prepare, payload)

            runtime.register_async_lane(runtime.default_lane, prepare_async)
        return runtime

    def test_timing_recording_correlates_repeated_edits_and_only_draws_latest_publication(self):
        source = object()
        recording = self.timing_module.Recording(1, source, (2, 3), {})
        white = (.31, .32)
        for signature, coordinates in (("a", white), ("b", (.33, .34)), ("a", white)):
            recording.accept_white(1, coordinates)
            recording.track_request(1, source, signature, signature, coordinates)

        recording.publication("b", 1, desired_signature="a", preparation_signature="b")
        recording.publication("a", 2, desired_signature="a", preparation_signature="a")
        for _ in range(2):
            recording.viewport_draw(width=800, height=600, shading="MATERIAL")
        report = recording.stop("user")

        self.assertEqual([item["acceptance_sequence"] for item in report["events"]
                          if item["stage"] == "grade_request"], [1, 3, 5])
        earlier, later, draw = report["events"][-3:]
        self.assertFalse(earlier["current"])
        self.assertTrue(later["current"])
        self.assertEqual(later["superseded_before_draw"], earlier["sequence"])
        self.assertEqual(draw["publication_sequence"], later["sequence"])
        self.assertEqual(draw["signature"], "a")

    def test_stopped_timing_recording_is_bounded_and_discards_late_worker_events(self):
        recording = self.timing_module.Recording(1, object(), (2, 3), {}, max_events=1)
        recording.emit("recorded")
        recording.emit("over_capacity")
        report = recording.stop("user")
        recording.emit("late_worker_completion")
        self.assertEqual(report["dropped_events"], 1)
        self.assertEqual([event["stage"] for event in report["events"]], ["recorded"])

    def test_compositor_frame_residual_subtracts_overlapping_addon_spans_once(self):
        recording = self.timing_module.Recording(
            1, None, (2, 3), {}, recording_type="compositor_playback", scene_pointer=4,
        )
        start = recording._start
        sequence = recording._append("playback_frame", start + 200, start + 200, {
            "frame": 2, "frame_interval_ns": 100, "interval_start_ns": 100,
        })
        recording._append("frame_reconciliation", start + 110, start + 170, {
            "timed_span": True,
        })
        recording._append("grade_refresh", start + 120, start + 140, {
            "timed_span": True,
        })
        recording._append("bake_routes_observe", start + 130, start + 160, {
            "timed_span": True,
        })

        frame = recording.stop("user")["events"][sequence - 1]

        self.assertEqual(frame["addon_busy_ns"], 60)
        self.assertEqual(frame["residual_ns"], 40)

    def test_compositor_callback_pairs_mark_overlap_and_unmatched_events(self):
        recording = self.timing_module.Recording(
            1, None, (2, 3), {}, recording_type="compositor_playback", scene_pointer=4,
        )
        recording.compositor_started(4)
        recording.compositor_started(4)
        recording.compositor_finished(4, "completed")
        recording.compositor_finished(4, "cancelled")
        recording.compositor_finished(4, "completed")
        recording.compositor_started(4)

        events = recording.stop("user")["events"]
        evaluations = [event for event in events if event["stage"] == "compositor_evaluation"]

        self.assertEqual([event["pair_status"] for event in evaluations], [
            "overlap", "overlap", "unmatched_finish", "unmatched_start",
        ])
        self.assertTrue(all(event["ambiguous"] for event in evaluations))

    def test_compositor_evaluations_capture_correlated_probe_context(self):
        recording = self.timing_module.Recording(
            1, None, (2, 3), {}, recording_type="compositor_branch_probe", scene_pointer=4,
        )
        recording.compositor_started(
            4, frame=12, playback=True, probe_condition="baked_isolated",
            probe_pass=2, probe_sample_index=9,
        )
        recording.compositor_finished(
            4, "completed", frame=12, playback=True,
            probe_condition="baked_isolated", probe_pass=2, probe_sample_index=9,
        )

        report = recording.stop("probe_complete")
        started = next(event for event in report["events"]
                       if event["stage"] == "compositor_evaluation_started")
        evaluation = next(event for event in report["events"]
                          if event["stage"] == "compositor_evaluation")

        self.assertEqual(report["schema_version"], 2)
        self.assertEqual(started["evaluation_id"], evaluation["evaluation_id"])
        self.assertEqual(evaluation["start_context"]["frame"], 12)
        self.assertEqual(evaluation["start_context"]["probe_condition"], "baked_isolated")
        self.assertEqual(evaluation["finish_context"]["probe_pass"], 2)

    def test_compositor_probe_summary_excludes_warmup_evaluations(self):
        recording = self.timing_module.Recording(
            1, None, (2, 3), {}, recording_type="compositor_branch_probe", scene_pointer=4,
        )
        recording.start_probe_phase(
            phase_id=1, pass_index=1, condition="live_connected", use_bake=False,
            disconnect_branch=None, start_frame=20, frame_count=35,
            warmup_frames=5, measured_frames=30,
        )
        recording.graph_snapshot(
            {"graph_hash": "probe-graph", "nodes": []}, "probe_phase",
            frame=20, playback=False,
        )
        for sample_index in (4, 6):
            recording.update_compositor_context(
                frame=19 + sample_index, probe_phase_id=1,
                probe_pass=1, probe_condition="live_connected",
                probe_sample_index=sample_index, probe_warmup_frames=5,
            )
            recording.compositor_started(4)
            recording.compositor_finished(4, "completed")
        recording.finish_probe_phase("completed")

        report = recording.stop("probe_complete")
        summary = report["probe_summary"]

        self.assertEqual(summary["phases"][1]["compositor_evaluation"]["count"], 1)
        self.assertEqual(summary["conditions"]["live_connected"]
                         ["compositor_evaluation"]["count"], 1)
        graph = next(event for event in report["events"]
                     if event["stage"] == "compositor_graph_snapshot")
        self.assertEqual(graph["probe_phase_id"], 1)
        self.assertEqual(graph["probe_condition"], "live_connected")
        self.assertEqual(graph["frame"], 20)

    def test_compositor_probe_rotates_conditions_and_drains_before_restore(self):
        phases = self.probe_module.PHASES
        self.assertEqual(len(phases), 12)
        self.assertEqual([phases[index]["condition"] for index in range(4)], [
            "live_connected", "live_isolated", "baked_connected", "baked_isolated",
        ])
        self.assertEqual([phases[index]["condition"] for index in range(4, 8)], [
            "live_isolated", "baked_connected", "baked_isolated", "live_connected",
        ])

        self.assertEqual(len(phases), self.probe.PHASE_COUNT)
        step, event = self.probe.step, self.probe.Event
        state = self.probe.new()
        for name in ("start", "links", "selected", "connected", "configured"):
            state, _ = step(state, event(name))
        self.assertEqual(state.frames_seen, 1)
        state, _ = step(state, event("playback_started"))
        self.assertEqual(state.frames_seen, 1)
        for _ in range(self.probe_module.FRAMES_PER_PHASE - 1):
            state, effect = step(state, event("frame"))
        self.assertEqual(effect.action, "stop_playback")
        self.assertEqual(state.status, "stopping")
        state, _ = step(state, event("playback_stopped"))
        waiting, _ = step(state, event("drain", pending_evaluations=1))
        self.assertEqual(waiting.status, "draining")
        advanced, _ = step(waiting, event("drain"))
        self.assertEqual(advanced.status, "configuring")
        self.assertEqual(advanced.phase_index, 1)
        cancelled, _ = step(state, event("cancel", reason="user"))
        self.assertEqual(cancelled.status, "draining")
        self.assertEqual(cancelled.reason, "user")
        restoring, _ = step(cancelled, event("drain"))
        retry, effect = step(restoring, event("restore_failed"))
        self.assertEqual((retry.status, effect.action), ("restoring", "restore"))
        self.assertIsNone(step(retry, event("connected"))[1].action)
        self.assertEqual(step(retry, event("restored"))[1].action, "finalize")

    def register_lut_lane(self, runtime, create_job):
        owner = SimpleNamespace(create_job=create_job, close=lambda: None)
        runtime.register_polled_lane("lut", owner, progressive=True)

    def wait_started(self, event):
        self.assertTrue(event.wait(10), "preparation did not start")

    @staticmethod
    def outcomes(publications):
        return tuple((item.source, item.signature, item.prepared, item.error)
                     for item in publications)

    def loop_read(self, runtime, read):
        async def perform():
            with runtime._lock:
                return read()
        return asyncio.run_coroutine_threadsafe(perform(), runtime.loop).result(10)

    def wait_settled(self, runtime, source):
        """Await worker retirement without draining the host publication mailbox."""
        async def settle():
            with runtime._lock:
                subscription = runtime._sources[source]
            await runtime._wait_source(subscription)
        asyncio.run_coroutine_threadsafe(settle(), runtime.loop).result(10)

    def wait_host_work(self, runtime):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with runtime._host_lock:
                if runtime._host_active is not None or runtime._host_queue:
                    return
            time.sleep(.001)
        self.fail("main-thread preparation was not queued")

    def schedule_lut_source(self, scheduler, runtime, source, publications):
        def advance():
            runtime.pump_main_thread((source,))
            publications.extend(runtime.collect((source,)))
            return (0.01 if runtime.pending_for(source)
                    or runtime.lane_busy("lut") else None)

        scheduler.submit(
            self.polling_module.consistency_task_key(source),
            "consistency",
            advance,
            on_pause=lambda: runtime.request_yield(source),
            pause_group="stack-preparation",
            resources=("gpu",),
        )

    def test_slow_orphan_retirement_preserves_cached_drag_and_grade_preview_turns(self):
        class Job:
            polls = 0
            closed = False

            def advance(self):
                self.polls += 1
                return None if self.polls < 73 else ("full", "obsolete")

            def close(self):
                self.closed = True

        job = Job()
        runtime = self.runtime()
        runtime.register_polled_lane(
            "lut", SimpleNamespace(create_job=lambda *_args: job, close=lambda: None),
        )
        source = object()
        runtime.request(source, "A", "A", lane="lut")
        self.wait_host_work(runtime)
        runtime.pump_main_thread((source,))
        runtime.forget(source)
        now = 0.
        scheduler = self.scheduler_module.WorkScheduler(clock=lambda: now)
        actions = []
        scheduler.submit("grade", "consistency", lambda: actions.append("grade") or .01,
                         image_preview=True, pause_group="stack-preparation")
        scheduler.submit("scope", "plot", lambda: actions.append("plot") or .01,
                         pause_group="capture", collect_plot=lambda: actions.append("check"))
        scheduler.prioritize_plot("scope")
        scheduler.submit("capture", "plot", lambda: actions.append("capture"),
                         resources=("gpu",), playback_capture=True)
        for _ in range(71):
            now += .1
            self.polling_module.observe_orphaned_work(runtime, scheduler)
            scheduler.advance()
        self.assertEqual(job.polls, 72)
        self.assertFalse(job.closed)
        self.assertNotIn("capture", actions)
        self.assertEqual(actions, ["plot", "grade", "check"] * 35 + ["plot"])
        now += .1
        scheduler.advance()
        self.assertTrue(job.closed)
        self.assertEqual(actions, ["plot", "grade", "check"] * 36)
        self.assertFalse(runtime.has_orphaned_host_work())
        self.assertEqual(runtime.collect((source,)), ())
        scheduler.withdraw("scope")
        scheduler.withdraw("grade")
        now += .1
        scheduler.advance()
        self.assertEqual(actions[-1], "capture")

    def test_failed_orphan_close_switches_to_exclusive_recovery_before_sharing(self):
        class Job:
            polls = 0
            closes = 0

            def advance(self):
                self.polls += 1
                return None if self.polls == 1 else ("full", "discarded")

            def close(self):
                self.closes += 1
                if self.closes == 1:
                    raise RuntimeError("writer still active")

        job = Job()
        runtime = self.runtime()
        self.register_lut_lane(runtime, lambda *_args: job)
        runtime.request(1, "A", "A", lane="lut")
        self.wait_host_work(runtime)
        runtime.pump_main_thread()
        runtime.forget(1)
        scheduler = self.scheduler_module.WorkScheduler(clock=lambda: 0.)
        actions = []
        scheduler.submit("scope", "plot", lambda: actions.append("plot"), collect_plot=lambda: None)
        self.polling_module.observe_orphaned_work(runtime, scheduler)
        self.assertTrue(scheduler.has_kind("retirement"))
        scheduler.advance()
        self.assertTrue(runtime.lane_busy("lut"))
        self.assertTrue(scheduler.has_kind("lifecycle"))
        self.assertFalse(scheduler.has_kind("retirement"))
        self.assertEqual(actions, [])
        scheduler.advance()
        self.assertEqual(job.closes, 2)
        self.assertFalse(runtime.has_orphaned_host_work())
        self.assertEqual(actions, [])
        scheduler.advance()
        self.assertEqual(actions, ["plot"])

    def test_forgotten_active_lut_job_gets_scheduler_owned_retirement_poll(self):
        class Job:
            def __init__(self):
                self.advances = 0
                self.cancel_calls = 0
                self.close_calls = 0

            def advance(self):
                self.advances += 1
                if self.advances == 1:
                    return "preview", "preview"
                if not self.cancel_calls:
                    raise AssertionError("orphaned preview job was not cancelled")
                return "full", "discarded"

            def cancel(self):
                self.cancel_calls += 1

            def close(self):
                self.close_calls += 1

        job = Job()
        runtime = self.runtime()
        runtime.register_polled_lane(
            "lut", SimpleNamespace(create_job=lambda *_args: job, close=lambda: None),
            progressive=True,
        )
        scheduler = self.scheduler_module.WorkScheduler()
        source = object()
        publications = []
        runtime.request(source, "A", "A", lane="lut")
        self.wait_host_work(runtime)
        self.schedule_lut_source(scheduler, runtime, source, publications)
        scheduler.advance()
        self.assertEqual(job.advances, 1)
        self.assertEqual([item.quality for item in publications], ["preview"])

        self.polling_module.release_source(source, runtime, scheduler)
        self.polling_module.observe_orphaned_work(runtime, scheduler)
        retirement_key = ("grade", "preparation-retirement")
        self.assertTrue(scheduler.has(retirement_key))

        scheduler.advance()

        self.assertEqual(job.cancel_calls, 1)
        self.assertEqual(job.close_calls, 1)
        self.assertFalse(scheduler.has(retirement_key))
        self.assertEqual(runtime.collect((source,)), ())
        self.assertFalse(runtime.has_orphaned_host_work())
        with runtime._host_lock:
            self.assertIsNone(runtime._host_active)

    def test_shared_lut_job_stays_with_remaining_source_after_first_source_forget(self):
        class Job:
            def __init__(self):
                self.advances = 0
                self.cancel_calls = 0
                self.close_calls = 0

            def advance(self):
                self.advances += 1
                if self.advances == 1:
                    return "preview", "preview"
                return "full", "shared result"

            def cancel(self):
                self.cancel_calls += 1

            def close(self):
                self.close_calls += 1

        job = Job()
        created = []

        def create_job(*_args):
            created.append("created")
            return job

        runtime = self.runtime()
        runtime.register_polled_lane(
            "lut", SimpleNamespace(create_job=create_job, close=lambda: None),
            progressive=True,
        )
        scheduler = self.scheduler_module.WorkScheduler()
        first, remaining = object(), object()
        first_publications, remaining_publications = [], []
        runtime.request(first, "same", "same", lane="lut")
        self.wait_host_work(runtime)
        runtime.request(remaining, "same", "same", lane="lut")
        self.schedule_lut_source(scheduler, runtime, first, first_publications)
        self.schedule_lut_source(scheduler, runtime, remaining, remaining_publications)
        scheduler.advance()
        self.assertEqual(job.advances, 1)

        self.polling_module.release_source(first, runtime, scheduler)
        self.polling_module.observe_orphaned_work(runtime, scheduler)
        retirement_key = ("grade", "preparation-retirement")
        self.assertFalse(scheduler.has(retirement_key))

        deadline = time.monotonic() + 10
        while (not any(item.quality == "full" for item in remaining_publications)
               and time.monotonic() < deadline):
            scheduler.advance()
            time.sleep(0.001)

        self.assertEqual(len(created), 1)
        self.assertEqual(job.cancel_calls, 0)
        self.assertEqual(job.close_calls, 1)
        self.assertEqual(
            (remaining_publications[-1].signature,
             remaining_publications[-1].prepared,
             remaining_publications[-1].quality),
            ("same", "shared result", "full"),
        )
        self.assertEqual(runtime.collect((first,)), ())

    def test_observer_failure_does_not_change_success_failure_or_recovery(self):
        observed = []

        def observer(event, **fields):
            observed.append((event, fields))
            raise RuntimeError("diagnostic writer unavailable")

        def prepare(value):
            if value == "bad":
                raise ValueError("preparation failed")
            return value

        runtime = self.runtime(prepare, on_event=observer)
        source = object()
        runtime.request(source, "A", "ready")
        self.assertEqual(self.outcomes(runtime.wait()), ((source, "A", "ready", None),))
        runtime.request(source, "B", "bad")
        failed = runtime.wait()
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].signature, "B")
        self.assertIsInstance(failed[0].error, ValueError)
        self.assertEqual(str(failed[0].error), "preparation failed")
        self.assertIn(("preparation_execute_finish", {
            "signature": "B", "lane": "default", "progressive": False,
            "error": "preparation failed", "error_type": "ValueError",
        }), observed)

        runtime.on_event = None
        count = len(observed)
        runtime.request(source, "C", "recovered")
        self.assertEqual(self.outcomes(runtime.wait()),
                         ((source, "C", "recovered", None),))
        runtime.forget(source)
        self.assertEqual(len(observed), count)

    def test_coordinator_failure_is_sticky_and_delivered_once(self):
        runtime = self.runtime(lambda value: value)
        source = object()
        runtime.request(source, "A", "A")
        self.wait_settled(runtime, source)
        failure = RuntimeError("coordinator loop failed")
        self.loop_read(runtime, lambda: runtime._fail(failure))

        self.assertIs(runtime.failure, failure)
        self.assertIs(runtime.pending_failure, failure)
        self.assertTrue(runtime.pending)
        self.assertEqual(runtime._publications, {})
        for operation in (
                lambda: runtime.request(source, "B", "B"),
                runtime.collect,
                runtime.wait,
        ):
            with self.assertRaises(self.runtime_module.PreparationCoordinatorError) as raised:
                operation()
            self.assertIs(raised.exception.__cause__, failure)

        attempt = runtime.begin_failure_delivery(admitted=True)
        self.assertTrue(runtime.finish_failure_delivery(
            attempt, same_generation=True, complete=True, protected=True))
        self.loop_read(runtime, lambda: runtime._fail(ValueError("later error")))
        self.assertIsNone(runtime.pending_failure)
        self.assertFalse(runtime.pending)
        self.assertIs(runtime.failure, failure)
        with self.assertRaises(self.runtime_module.PreparationCoordinatorError):
            runtime.collect()

    def test_failure_delivery_requires_an_exact_complete_protected_pass(self):
        runtime = self.runtime()
        self.assertTrue(runtime.admit_preparation())
        failure = RuntimeError("fatal coordinator failure")
        runtime._fail(failure)
        self.assertIsNone(runtime.begin_failure_delivery(admitted=False))
        for same_generation, complete, protected in (
                (False, True, True), (True, False, True), (True, True, False)):
            attempt = runtime.begin_failure_delivery(admitted=True)
            self.assertIsNotNone(attempt)
            self.assertIsNone(runtime.begin_failure_delivery(admitted=True))
            self.assertFalse(runtime.finish_failure_delivery(
                attempt, same_generation=same_generation, complete=complete, protected=protected))
            self.assertIs(runtime.pending_failure, failure)
        previous = runtime.begin_failure_delivery(admitted=True)
        self.assertFalse(runtime.admit_preparation())
        current = runtime.begin_failure_delivery(admitted=True)
        self.assertIsNot(previous, current)
        for token, expected in ((previous, False), (current, True), (current, False)):
            self.assertEqual(runtime.finish_failure_delivery(
                token, same_generation=True, complete=True, protected=True), expected)
        self.assertFalse(runtime.admit_preparation(protected=True))
        self.assertIsNone(runtime.pending_failure)
        self.assertFalse(runtime.admit_preparation())
        self.assertIs(runtime.pending_failure, failure)

    def test_failed_coordinator_keeps_polling_active_host_work_to_retirement(self):
        steps, created = [], []

        class Job:
            def __init__(self):
                self.complete = False
                self.cancel_calls = 0
                self.close_calls = 0

            def advance(self):
                steps.append("advance")
                return ("full", "prepared") if self.complete else None

            def cancel(self):
                self.cancel_calls += 1

            def close(self):
                self.close_calls += 1

        job = Job()

        class Owner:
            def create_job(self, payload, _progressive):
                created.append(payload)
                return job

            def close(self):
                pass

        runtime = self.runtime()
        runtime.register_polled_lane("host", Owner())
        self.addCleanup(setattr, job, "complete", True)
        active, queued = object(), object()
        runtime.request(active, "A", "A", lane="host")
        self.wait_host_work(runtime)
        self.assertTrue(runtime.pump_main_thread())
        self.assertEqual(steps, ["advance"])
        runtime.request(queued, "B", "B", lane="host")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with runtime._host_lock:
                if runtime._host_queue:
                    break
            time.sleep(.001)
        else:
            self.fail("successor preparation was not queued")

        failure = RuntimeError("coordinator loop failed")
        self.loop_read(runtime, lambda: runtime._fail(failure))
        attempt = runtime.begin_failure_delivery(admitted=True)
        self.assertTrue(runtime.finish_failure_delivery(
            attempt, same_generation=True, complete=True, protected=True))
        self.assertTrue(runtime.pending)
        self.assertTrue(runtime.pump_main_thread())
        self.assertEqual(job.cancel_calls, 1)
        self.assertTrue(runtime.pending)

        job.complete = True
        self.assertTrue(runtime.pump_main_thread())
        self.assertEqual(job.close_calls, 1)
        self.assertFalse(runtime.pump_main_thread())
        self.assertEqual(created, ["A"])
        self.assertFalse(runtime.pending)

    def test_trace_correlates_latest_inputs_and_replaced_publications(self):
        started, release = threading.Event(), threading.Event()
        observed, calls = [], []
        prepared = object()

        def observer(event, **fields):
            observed.append((event, fields))

        def prepare(payload):
            calls.append(payload["key"])
            if payload["key"] == "A":
                started.set()
                self.assertTrue(release.wait(10))
            return prepared

        runtime = self.runtime(prepare, on_event=observer)
        self.addCleanup(release.set)
        source = object()
        runtime.request(source, "A", {"key": "A", "private": object()})
        self.wait_started(started)
        for signature in ("B", "C"):
            runtime.request(source, signature, {"key": signature, "private": object()})
        release.set()
        self.wait_settled(runtime, source)
        runtime.request(source, "D", {"key": "D", "private": object()})
        self.wait_settled(runtime, source)
        self.assertEqual(self.outcomes(runtime.collect()),
                         ((source, "D", prepared, None),))
        runtime.forget(source)

        self.assertEqual(calls, ["A", "C", "D"])
        requests = [fields for event, fields in observed if event == "preparation_request"]
        self.assertEqual([row["signature"] for row in requests], ["A", "B", "C", "D"])
        self.assertEqual([row["previous_signature"] for row in requests], [None, "A", "B", "C"])
        publications = [fields for event, fields in observed
                        if event == "preparation_publication"]
        self.assertEqual([(row["signature"], row["replaced_signature"])
                          for row in publications], [("A", None), ("C", "A"), ("D", "C")])
        collected = [fields for event, fields in observed if event == "preparation_collection"]
        self.assertEqual([row["signature"] for row in collected], ["D"])
        source_rows = [fields for _event, fields in observed if "source_id" in fields]
        self.assertEqual({row["source_id"] for row in source_rows}, {id(source)})
        self.assertEqual(len({row["subscription_id"] for row in source_rows}), 1)
        self.assertEqual(observed[-1][0], "preparation_forget")
        # Opaque input/result/source objects must never escape into diagnostics.
        json.dumps(observed, allow_nan=False)

    def test_trace_distinguishes_inflight_and_cached_shared_work(self):
        started, release, joined = (threading.Event() for _ in range(3))
        observed, calls = [], []

        def observer(event, **fields):
            observed.append((event, fields))
            if event == "preparation_reuse" and fields["kind"] == "inflight":
                joined.set()

        def prepare(value):
            calls.append(value)
            started.set()
            self.assertTrue(release.wait(10))
            return value

        runtime = self.runtime(prepare, on_event=observer)
        self.addCleanup(release.set)
        first, second, third = object(), object(), object()
        runtime.request(first, "same", "prepared", playback_session=1)
        self.wait_started(started)
        runtime.request(second, "same", "prepared", playback_session=2)
        self.wait_started(joined)
        release.set()
        publications = runtime.wait()
        self.assertEqual({item.source: item.playback_session for item in publications},
                         {first: 1, second: 1})
        runtime.request(third, "same", "prepared", playback_session=2)
        cached = runtime.wait()
        self.assertEqual(self.outcomes(cached),
                         ((third, "same", "prepared", None),))
        self.assertEqual(cached[0].playback_session, 2)

        reused = [fields for event, fields in observed if event == "preparation_reuse"]
        self.assertEqual([(row["source_id"], row["signature"], row["kind"])
                          for row in reused],
                         [(id(second), "same", "inflight"), (id(third), "same", "cache")])
        self.assertEqual(calls, ["prepared"])
        self.assertEqual(sum(event == "preparation_execute_start" for event, _ in observed), 1)
        self.assertEqual(sum(event == "preparation_execute_finish" for event, _ in observed), 1)

    def test_drag_keeps_only_latest_and_starts_successor_without_polling(self):
        started_a, started_d = threading.Event(), threading.Event()
        release_a, release_d = threading.Event(), threading.Event()
        calls, worker_threads = [], []

        def prepare(payload):
            settings, space = payload
            calls.append(settings)
            worker_threads.append(threading.get_ident())
            if settings == "A":
                started_a.set()
                self.assertTrue(release_a.wait(10))
            elif settings == "D":
                started_d.set()
                self.assertTrue(release_d.wait(10))
            return settings, space

        runtime = self.runtime(prepare)
        self.addCleanup(release_a.set)
        self.addCleanup(release_d.set)
        source = object()
        runtime.request(source, "A", ("A", "space"))
        self.wait_started(started_a)
        for value in range(1000):
            runtime.request(source, str(value), (value, "space"))
        runtime.request(source, "D", ("D", "space"))
        counts = self.loop_read(runtime, lambda: (
            len(runtime._sources), len(runtime._jobs), len(runtime._tasks),
            next(iter(runtime._records.values())).state.desired_signature,
        ))
        self.assertEqual(counts, (1, 1, 1,
                                  self.runtime_module._request_signature("default", "D", False)))
        release_a.set()
        self.wait_started(started_d)
        self.assertEqual(calls, ["A", "D"])
        publications = runtime.collect()
        self.assertEqual(self.outcomes(publications), ((source, "A", ("A", "space"), None),))
        self.assertEqual(publications[0].quality, "full")
        self.assertEqual(publications[0].lane, "default")
        release_d.set()
        publications = runtime.wait()
        self.assertEqual(self.outcomes(publications), ((source, "D", ("D", "space"), None),))
        self.assertFalse(runtime.pending)
        self.assertTrue(all(thread != threading.get_ident() for thread in worker_threads))
        self.assertTrue(all(thread != runtime._thread.ident for thread in worker_threads))

    def test_preview_and_cancellation_keep_host_slot_until_physical_retirement(self):
        retire = threading.Event()
        created = []
        closed = []

        class HeldRefinement:
            cancelled = False
            preview_emitted = False

            def advance(self):
                if not self.preview_emitted:
                    self.preview_emitted = True
                    return "preview", "A"
                if not retire.is_set():
                    return None
                raise RuntimeError("superseded refinement retired")

            def cancel(self):
                self.cancelled = True

            def close(self):
                assert retire.is_set()
                closed.append("A")

        first_job = HeldRefinement()

        def create_job(settings, progressive):
            self.assertTrue(progressive)
            created.append(settings)
            if settings == "A":
                return first_job
            return PolledJob((("full", settings),))

        runtime = self.runtime()
        self.register_lut_lane(runtime, create_job)
        self.addCleanup(retire.set)
        source = object()
        runtime.request(source, "A", "A", lane="lut", playback_session=1)
        self.wait_host_work(runtime)
        self.assertTrue(runtime.pump_main_thread())
        preview, = runtime.collect()
        self.assertEqual((preview.signature, preview.prepared, preview.quality,
                          preview.playback_session), ("A", "A", "preview", 1))

        runtime.request(source, "B", "B", lane="lut")
        self.assertTrue(runtime.pump_main_thread())
        self.assertTrue(first_job.cancelled)
        self.assertEqual(created, ["A"])
        self.assertEqual(closed, [])
        state = self.loop_read(
            runtime, lambda: next(iter(runtime._records.values())).state
        )
        self.assertEqual((state.running_signature, state.desired_signature), (
            self.runtime_module._request_signature("lut", "A", True),
            self.runtime_module._request_signature("lut", "B", True),
        ))

        retire.set()
        latest = runtime.wait()
        self.assertEqual(closed, ["A"])
        self.assertEqual(self.outcomes(latest), ((source, "B", "B", None),))
        self.assertIsNone(latest[0].playback_session)
        self.assertEqual(created, ["A", "B"])

    def test_returning_demand_before_queue_withdrawal_delivery_uses_latest_snapshot(self):
        created = []

        def create(payload, _progressive):
            created.append(payload)
            return PolledJob((("full", payload),))

        runtime = self.runtime()
        self.register_lut_lane(runtime, create)
        runtime.request(1, "A", "old", lane="lut")
        self.wait_host_work(runtime)
        with runtime._lock:
            runtime.request(1, "B", "B", lane="lut")
            runtime.request(1, "A", "latest", lane="lut")
        self.assertEqual(self.outcomes(runtime.wait()), ((1, "A", "latest", None),))
        self.assertEqual(created, ["latest"])

    def test_returning_demand_during_cancellation_restarts_only_after_retirement(self):
        calls = []

        class CancelledRefinement(PolledJob):
            def cancel(self):
                calls.append("cancel")

            def close(self):
                calls.append("close")

        def interrupted():
            yield "preview", "draft"
            yield None
            raise CancelledError("cancelled")

        def create(payload, _progressive):
            calls.append(payload)
            if len(calls) == 1:
                return CancelledRefinement(interrupted())
            return PolledJob((("full", payload),))

        runtime = self.runtime()
        self.register_lut_lane(runtime, create)
        runtime.request(1, "A", "A", lane="lut")
        self.wait_host_work(runtime)
        runtime.pump_main_thread()
        self.assertEqual(runtime.collect()[0].quality, "preview")
        runtime.request(1, "B", "B", lane="lut")
        runtime.pump_main_thread()
        self.assertEqual(calls, ["A", "cancel"])
        runtime.request(1, "A", "A", lane="lut")
        runtime.request(2, "A", "A", lane="lut")
        runtime.pump_main_thread()
        self.assertEqual(calls, ["A", "cancel", "close"])
        self.assertEqual(sorted(self.outcomes(runtime.wait())), [
            (1, "A", "A", None), (2, "A", "A", None),
        ])
        self.assertEqual(calls, ["A", "cancel", "close", "A"])

    def test_completed_result_wins_a_cancellation_race(self):
        job = PolledJob((None, ("full", "finished")))
        job.cancel = lambda: None
        runtime = self.runtime()
        self.register_lut_lane(runtime, lambda *_: job)
        runtime.request(1, "A", "A", lane="lut")
        self.wait_host_work(runtime)
        runtime.pump_main_thread()
        self.assertTrue(runtime.request_yield(1))
        self.assertEqual(self.outcomes(runtime.wait()), ((1, "A", "finished", None),))

    def test_malformed_preview_retains_blocked_writer_and_rejects_waiters_once(self):
        created = []
        retired = threading.Event()

        class LiveWriter:
            polls = 0
            closes = 0

            def advance(self):
                self.polls += 1
                raise ValueError("malformed preview")

            def close(self):
                self.closes += 1
                if not retired.is_set():
                    raise RuntimeError("writer still active")

        job = LiveWriter()

        def create(value, _progressive):
            created.append(value)
            return job if len(created) == 1 else PolledJob((("full", value),))

        runtime = self.runtime(lambda value: value)
        self.addCleanup(retired.set)
        self.register_lut_lane(runtime, create)
        runtime.request(1, "A", "A", lane="lut")
        self.wait_host_work(runtime)
        runtime.pump_main_thread()
        self.wait_settled(runtime, 1)
        self.assertTrue(runtime.lane_busy("lut"))
        self.assertTrue(runtime.has_orphaned_host_work())
        self.assertFalse(runtime.poll_yielded_lane("lut"))
        self.assertEqual(job.closes, 2)

        # A retry cannot keep the scheduler reservation needed for the
        # failed source to collect and display its error.
        scheduler = self.scheduler_module.WorkScheduler(clock=lambda: 0.0)
        receipts = []
        self.schedule_lut_source(scheduler, runtime, 1, receipts)
        self.polling_module.observe_orphaned_work(runtime, scheduler)
        scheduler.advance()
        self.assertEqual(receipts, [])
        scheduler.advance()
        error, = receipts
        self.assertIsInstance(error.error, ExceptionGroup)
        self.assertFalse(runtime.poll_yielded_lane("lut"))

        runtime.request(2, "B", "B", lane="lut")
        runtime.request(3, "async", "async")
        rescue = threading.Timer(10, retired.set)
        self.addCleanup(rescue.cancel)
        rescue.start()
        rejected, = runtime.wait((2,))
        rescue.cancel()
        self.assertFalse(retired.is_set(), "wait blocked behind a failed close")
        self.assertIsInstance(rejected.error, RuntimeError)
        self.assertEqual(self.outcomes(runtime.wait((3,))), ((3, "async", "async", None),))
        self.assertEqual(created, ["A"])
        self.assertEqual(job.polls, 1)
        retired.set()
        self.assertFalse(runtime.poll_orphaned_host_work())
        self.assertFalse(runtime.pending)
        self.assertEqual(runtime.collect(), ())
        runtime.request(1, "A", "A", lane="lut")
        self.assertEqual(self.outcomes(runtime.wait()), ((1, "A", "A", None),))
        self.assertEqual(created, ["A", "A"])

    def test_shutdown_drops_queue_and_retains_failed_writer_until_backend_retires(self):
        created = []
        retired = threading.Event()

        class Backend:
            def create_job(self, payload, _progressive):
                created.append(payload)
                return self

            def advance(self):
                return "full", "not committed"

            def close(self):
                if not retired.is_set():
                    raise RuntimeError("live writer")

        runtime = self.runtime()
        self.addCleanup(retired.set)
        runtime.register_polled_lane("lut", Backend())
        runtime.request(1, "A", "A", lane="lut")
        self.wait_host_work(runtime)
        runtime.request(2, "B", "B", lane="lut")
        runtime.pump_main_thread()
        self.wait_settled(runtime, 1)
        failed, = runtime.collect((1,))
        self.assertIsInstance(failed.error, RuntimeError)
        self.assertIsNone(failed.prepared)
        self.assertFalse(runtime._prepared)
        with self.assertRaises(ExceptionGroup):
            runtime.close()
        self.assertTrue(runtime.lane_busy("lut"))
        self.assertEqual(created, ["A"])
        retired.set()
        runtime.close()
        self.assertFalse(runtime.lane_busy("lut"))

    def test_shutdown_fence_prevents_claim_before_async_queue_cleanup(self):
        runtime = self.runtime()
        created = []

        def create(value, _progressive):
            created.append(value)
            return PolledJob((("full", value),))

        self.register_lut_lane(runtime, create)
        runtime.request(1, "A", "A", lane="lut")
        self.wait_host_work(runtime)
        # close() sets the fence before its coordinator coroutine runs.
        # Force one host pump into that exact window.
        with runtime._lock:
            runtime.closed = True
        self.assertFalse(runtime.pump_main_thread())
        self.assertEqual(created, [])
        runtime.close()
        self.assertFalse(runtime.pending)

    def test_no_host_calls_without_policy_authorization(self):
        runtime = self.runtime()
        policy = self.runtime_module.host_policy
        step = policy.step
        calls = []

        def create(*_):
            calls.append("create")
            return PolledJob((None, ("full", "ready")))

        self.register_lut_lane(runtime, create)
        runtime.request(1, "A", "A", lane="lut")
        self.wait_host_work(runtime)

        def deny(state, event):
            if event.kind == denied:
                return state, policy.Effects()
            return step(state, event)

        with patch.object(policy, "step", side_effect=deny):
            denied = "select"
            runtime.pump_main_thread()
            self.assertFalse(calls)
            denied = "turn"
            runtime.pump_main_thread()
            self.assertEqual(calls, ["create"])
        runtime.pump_main_thread()
        self.assertIsNotNone(runtime._host_active)
        self.assertEqual(self.outcomes(runtime.wait()), ((1, "A", "ready", None),))

    def test_host_callbacks_cannot_reenter_pumping_or_wait_for_themselves(self):
        runtime = self.runtime()

        def steps():
            self.assertFalse(runtime.pump_main_thread())
            with self.assertRaisesRegex(RuntimeError, "inside a host"):
                runtime.wait()
            with self.assertRaisesRegex(RuntimeError, "inside a host"):
                runtime.close()
            yield "full", "done"

        self.register_lut_lane(runtime, lambda *_: PolledJob(steps()))
        runtime.request(1, "A", "A", lane="lut")
        self.assertEqual(self.outcomes(runtime.wait()), ((1, "A", "done", None),))

    def test_scheduler_yield_requests_active_source_cancellation_once(self):
        retire = threading.Event()

        class HeldJob:
            cancelled = False

            def advance(self):
                if not retire.is_set():
                    return None
                raise CancelledError("yielded Stack job retired")

            def cancel(self):
                self.cancelled = True

            def close(self):
                assert retire.is_set()

        job = HeldJob()
        runtime = self.runtime()
        self.register_lut_lane(runtime, lambda *_args: job)
        source = object()
        runtime.request(source, "current", "current", lane="lut")
        self.wait_host_work(runtime)
        self.assertTrue(runtime.pump_main_thread())

        self.assertTrue(runtime.request_yield(source))
        self.assertTrue(job.cancelled)
        self.assertFalse(runtime.request_yield(source))

        retire.set()
        self.addCleanup(retire.set)
        self.assertTrue(runtime.pump_main_thread())
        self.assertTrue(runtime.pending_for(source))
        self.assertTrue(runtime.is_running(source))
        runtime.close()

    def test_poll_yielded_lane_retires_without_restarting_queued_stack_work(self):
        retire = threading.Event()

        class HeldJob:
            def advance(self):
                if not retire.is_set():
                    return None
                raise CancelledError("yielded Stack job retired")

            def cancel(self):
                pass

            def close(self):
                assert retire.is_set()

        runtime = self.runtime()
        self.register_lut_lane(runtime, lambda *_args: HeldJob())
        source = object()
        runtime.request(source, "current", "current", lane="lut")
        self.wait_host_work(runtime)
        self.assertTrue(runtime.pump_main_thread())

        self.assertTrue(runtime.request_yield_lane("lut"))
        self.assertFalse(runtime.poll_yielded_lane("lut"))
        retire.set()
        self.assertTrue(runtime.poll_yielded_lane("lut"))
        self.assertTrue(runtime.pending_for(source))
        self.assertTrue(runtime.is_running(source))
        with runtime._host_lock:
            self.assertIsNone(runtime._host_active)
            self.assertEqual(len(runtime._host_queue), 1)

    def test_polled_stack_advances_while_async_grade_is_pending(self):
        started_grade = threading.Event()
        release = threading.Event()
        thread_ids = {}

        def prepare_grade(settings):
            thread_ids["grade"] = threading.get_ident()
            started_grade.set()
            self.assertTrue(release.wait(10))
            return settings

        def stack_steps(settings):
            thread_ids["stack"] = threading.get_ident()
            yield "full", settings

        runtime = self.runtime(prepare_grade, default_lane="grade")
        self.register_lut_lane(runtime, lambda settings, _: PolledJob(stack_steps(settings)))
        self.addCleanup(release.set)
        grade, stack = object(), object()
        runtime.request(grade, "grade", "grade")
        self.wait_started(started_grade)
        runtime.request(stack, "stack", "stack", lane="lut")
        result, = runtime.wait((stack,))
        self.assertEqual((result.lane, result.prepared), ("lut", "stack"))
        self.assertTrue(runtime.pending)
        self.assertEqual(thread_ids["stack"], threading.get_ident())
        self.assertNotEqual(thread_ids["grade"], threading.get_ident())
        release.set()
        result, = runtime.wait()
        self.assertEqual((result.lane, result.prepared), ("grade", "grade"))

    def test_lut_final_only_request_starts_job_without_preview(self):
        calls = []

        def create_job(settings, progressive):
            calls.append(progressive)
            return PolledJob((("full", ("65-cube", settings)),))

        runtime = self.runtime()
        self.register_lut_lane(runtime, create_job)
        source = object()
        runtime.request(source, "A", "A", lane="lut", progressive=False)
        publications = runtime.wait()
        self.assertEqual(self.outcomes(publications),
                         ((source, "A", ("65-cube", "A"), None),))
        self.assertEqual(calls, [False])
        self.assertEqual([item.quality for item in publications], ["full"])
        self.assertFalse(publications[0].progressive)

    def test_main_thread_lane_retires_superseded_refinement_after_preview(self):
        main_ident = threading.get_ident()
        advanced = []
        closed = []

        class Job:
            def __init__(self, settings, progressive):
                self.settings = settings
                self.progressive = progressive
                self.step = 0

            def advance(self):
                self.assert_main()
                self.step += 1
                advanced.append((self.settings, self.step))
                if self.progressive and self.step == 1:
                    return "preview", ("preview", self.settings)
                if self.step == 2 or not self.progressive:
                    return "full", ("full", self.settings)
                return None

            @staticmethod
            def assert_main():
                if threading.get_ident() != main_ident:
                    raise AssertionError("GPU job advanced off the host thread")

            def close(self):
                self.assert_main()
                closed.append(self.settings)

        class Owner:
            def create_job(self, settings, progressive):
                return Job(settings, progressive)

            def close(self):
                pass

        runtime = self.runtime()
        runtime.register_polled_lane("lut", Owner(), progressive=True)
        source = object()
        runtime.request(source, "A", "A", lane="lut")
        self.wait_host_work(runtime)
        self.assertTrue(runtime.pending)
        self.assertTrue(runtime.pump_main_thread())
        previews = runtime.collect()
        self.assertEqual([(item.signature, item.quality, item.prepared)
                          for item in previews],
                         [("A", "preview", ("preview", "A"))])

        runtime.request(source, "B", "B", lane="lut")
        self.assertTrue(runtime.pump_main_thread())
        self.assertTrue(runtime.pending)
        self.assertEqual(advanced, [("A", 1)])
        self.assertEqual(closed, ["A"])

        self.wait_host_work(runtime)
        self.assertTrue(runtime.pump_main_thread())
        self.assertEqual(advanced, [("A", 1), ("B", 1)])
        previews = runtime.collect()
        self.assertEqual([(item.signature, item.quality, item.prepared)
                          for item in previews],
                         [("B", "preview", ("preview", "B"))])
        self.assertTrue(runtime.pump_main_thread())
        results = runtime.wait((source,))
        self.assertEqual([(item.signature, item.quality, item.prepared)
                          for item in results],
                         [("B", "full", ("full", "B"))])
        self.assertEqual(closed, ["A", "B"])

    def test_main_thread_wait_pumps_the_host_lane(self):
        calls = []

        class Job:
            def advance(self):
                calls.append(threading.get_ident())
                return "full", "prepared"

            def close(self):
                pass

        class Owner:
            def create_job(self, *_args):
                return Job()

            def close(self):
                pass

        runtime = self.runtime()
        runtime.register_polled_lane("lut", Owner())
        source = object()
        runtime.request(source, "A", "A", lane="lut")
        result = runtime.wait((source,))
        self.assertEqual([(item.signature, item.prepared, item.quality)
                          for item in result], [("A", "prepared", "full")])
        self.assertTrue(calls)
        self.assertEqual(set(calls), {threading.get_ident()})

    def test_scoped_wait_starts_only_selected_host_work(self):
        started = []

        def create_job(value, _progressive):
            started.append(value)
            return PolledJob((("full", value),))

        runtime = self.runtime()
        self.register_lut_lane(runtime, create_job)
        older, selected = object(), object()
        runtime.request(older, "older", "older", lane="lut", progressive=False)
        self.wait_host_work(runtime)
        runtime.request(selected, "selected", "selected", lane="lut", progressive=False)

        receipt, = runtime.wait(iter((selected,)))
        self.assertIs(receipt.source, selected)
        self.assertEqual(started, ["selected"])
        receipt, = runtime.wait()
        self.assertIs(receipt.source, older)
        self.assertEqual(started, ["selected", "older"])

    def test_scoped_collection_leaves_unrelated_mailbox_pending(self):
        runtime = self.runtime(lambda value: value)
        older, selected = object(), object()
        runtime.request(older, "older", "older")
        runtime.request(selected, "selected", "selected")
        self.wait_settled(runtime, older)
        self.wait_settled(runtime, selected)

        receipt, = runtime.collect((selected,))
        self.assertIs(receipt.source, selected)
        self.assertTrue(runtime.pending)
        self.assertTrue(runtime.pending_for(older))
        self.assertFalse(runtime.pending_for(selected))
        receipt, = runtime.collect()
        self.assertIs(receipt.source, older)

    def test_priority_host_work_waits_for_retirement_then_runs_before_resume(self):
        retire = threading.Event()
        calls = []

        class BackgroundJob:
            def advance(self):
                if not retire.is_set():
                    return None
                raise CancelledError("background writer retired")

            def cancel(self):
                calls.append("cancel")

            def close(self):
                if not retire.is_set():
                    raise RuntimeError("background writer still active")
                calls.append("close")

        def create_job(value, _progressive):
            first = not calls
            calls.append(value)
            return BackgroundJob() if first else PolledJob((("full", value),))

        runtime = self.runtime()
        self.addCleanup(retire.set)
        self.register_lut_lane(runtime, create_job)
        background, foreground = object(), object()
        runtime.request(background, "background", "background", lane="lut")
        self.wait_host_work(runtime)
        self.assertTrue(runtime.pump_main_thread())
        self.assertTrue(runtime.pump_main_thread((foreground,), preempt=True))
        self.assertEqual(calls, ["background"])

        runtime.request(foreground, "foreground", "foreground", lane="lut")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with runtime._host_lock:
                if runtime._host_queue:
                    break
            time.sleep(.001)
        else:
            self.fail("foreground preparation was not queued")

        self.assertTrue(runtime.pump_main_thread((foreground,), preempt=True))
        self.assertTrue(runtime.pump_main_thread((foreground,), preempt=True))
        self.assertEqual(calls, ["background", "cancel"])
        self.assertTrue(runtime.is_running(background))
        self.assertEqual(runtime.collect((background,)), ())

        retire.set()
        receipt, = runtime.wait((foreground,), preempt=True)
        self.assertIs(receipt.source, foreground)
        self.assertEqual(calls, ["background", "cancel", "close", "foreground"])
        self.assertTrue(runtime.pending_for(background))
        self.assertTrue(runtime.is_running(background))
        receipt, = runtime.wait((background,))
        self.assertIs(receipt.source, background)
        self.assertEqual(calls[-1], "background")
        self.assertIsNone(receipt.error)
        self.assertFalse(runtime.is_running(background))

    def test_serial_lane_skips_superseded_work_before_worker_start(self):
        release_first = threading.Event()
        first_started = threading.Event()
        started = []

        async def prepare(value):
            started.append(value)
            if value == "first":
                first_started.set()
                await asyncio.to_thread(release_first.wait, 10)
            return value

        runtime = self.runtime()
        self.addCleanup(release_first.set)
        runtime.register_async_lane(runtime.default_lane, prepare, serial=True)
        first, second = object(), object()
        runtime.request(first, "first", "first")
        self.assertTrue(runtime.lane_busy(runtime.default_lane))
        self.wait_started(first_started)
        self.assertTrue(runtime.is_running(first))
        self.assertFalse(runtime.is_running(second))
        runtime.request(second, "obsolete", "obsolete")
        self.loop_read(runtime, lambda: None)
        runtime.request(second, "latest", "latest")
        release_first.set()

        receipts = runtime.wait()
        self.assertEqual(started, ["first", "latest"])
        self.assertEqual({receipt.signature for receipt in receipts}, {"first", "latest"})
        self.assertFalse(runtime.lane_busy(runtime.default_lane))
        self.assertFalse(runtime.is_running(first))

    def test_serial_withdrawal_restarts_equal_demand_before_receipt(self):
        runtime = self.runtime()
        started = []

        async def prepare(value):
            started.append(value)
            return value

        runtime.register_async_lane(runtime.default_lane, prepare, serial=True)
        source = object()
        execute = runtime._execute

        async def return_demand(snapshot):
            if snapshot.payload != "original":
                return await execute(snapshot)
            # The queued task sees B at admission. A returns before the
            # coordinator can consume the withdrawal of the original A.
            runtime.request(source, "B", "superseded")
            outcome = await execute(snapshot)
            runtime.request(source, "A", "returning")
            return outcome

        with patch.object(runtime, "_execute", return_demand):
            runtime.request(source, "A", "original")
            receipt, = runtime.wait()
        self.assertIsNone(receipt.error)
        self.assertEqual((receipt.signature, receipt.prepared), ("A", "returning"))
        self.assertEqual(started, ["returning"])

    def test_forgotten_host_request_is_removed_before_gpu_job_starts(self):
        created = []

        class Job:
            def advance(self):
                raise AssertionError("forgotten GPU work must not start")

            def close(self):
                pass

        class Owner:
            def create_job(self, settings, *_args):
                created.append(settings)
                return Job()

            def close(self):
                pass

        runtime = self.runtime()
        runtime.register_polled_lane("lut", Owner())
        source = object()
        runtime.request(source, "A", "A", lane="lut")
        self.wait_host_work(runtime)

        runtime.forget(source)

        with runtime._host_lock:
            self.assertFalse(runtime._host_queue)
            self.assertIsNone(runtime._host_active)
        self.assertEqual(created, [])
        self.assertFalse(runtime.pending)

    def test_latest_host_request_replaces_queued_work_before_gpu_job_starts(self):
        created = []

        class Job:
            def __init__(self, settings):
                self.settings = settings

            def advance(self):
                return "full", self.settings

            def close(self):
                pass

        class Owner:
            def create_job(self, settings, *_args):
                created.append(settings)
                return Job(settings)

            def close(self):
                pass

        runtime = self.runtime()
        runtime.register_polled_lane("lut", Owner())
        source = object()
        runtime.request(source, "A", "A", lane="lut")
        self.wait_host_work(runtime)

        runtime.request(source, "B", "B", lane="lut")

        result = runtime.wait((source,))
        self.assertEqual([(item.signature, item.prepared, item.quality)
                          for item in result], [("B", "B", "full")])
        self.assertEqual(created, ["B"])
        self.assertFalse(runtime.pending)

    def test_re_requested_signature_does_not_join_withdrawn_host_work(self):
        created = []

        class Job:
            def __init__(self, settings):
                self.settings = settings

            def advance(self):
                return "full", self.settings

            def close(self):
                pass

        class Owner:
            def create_job(self, settings, *_args):
                created.append(settings)
                return Job(settings)

            def close(self):
                pass

        runtime = self.runtime()
        runtime.register_polled_lane("lut", Owner())
        old_source, new_source = object(), object()
        runtime.request(old_source, "same", "same", lane="lut")
        self.wait_host_work(runtime)
        runtime.forget(old_source)

        runtime.request(new_source, "same", "same", lane="lut")

        result = runtime.wait((new_source,))
        self.assertEqual([(item.signature, item.prepared, item.error)
                          for item in result], [("same", "same", None)])
        self.assertEqual(created, ["same"])
        self.assertFalse(runtime.pending)

    def test_unsupported_progressive_request_is_rejected_before_admission(self):
        calls = []
        runtime = self.runtime(lambda settings: calls.append(settings))
        with self.assertRaisesRegex(ValueError, "does not support previews: default"):
            runtime.request(object(), "A", "A", progressive=True)
        self.assertEqual(self.loop_read(runtime, lambda: (
            len(runtime._sources), len(runtime._records), len(runtime._jobs),
            len(runtime._tasks), len(runtime._publications),
        )), (0, 0, 0, 0, 0))
        self.assertEqual(calls, [])
        self.assertFalse(runtime.pending)

    def test_uncollected_results_keep_only_latest_success_per_source(self):
        def create_job(settings, progressive):
            self.assertTrue(progressive)
            return PolledJob((("preview", ("33-cube", settings)),
                              ("full", ("65-cube", settings))))

        runtime = self.runtime()
        self.register_lut_lane(runtime, create_job)
        source = object()
        for index in range(30):
            signature = str(index)
            runtime.request(source, signature, signature, lane="lut")
            self.wait_host_work(runtime)
            self.assertTrue(runtime.pump_main_thread())
            self.assertTrue(runtime.pump_main_thread())
            self.wait_settled(runtime, source)
            self.assertEqual(self.loop_read(runtime, lambda: (
                len(runtime._publications),
                sum(len(slots) for slots in runtime._publications.values()),
                len(runtime._prepared),
            )), (1, 1, 1))
        result = runtime.collect()
        self.assertEqual(self.outcomes(result),
                         ((source, "29", ("65-cube", "29"), None),))
        self.assertEqual(result[0].quality, "full")

    def test_current_failure_supersedes_uncollected_preview(self):
        def steps(settings):
            yield "preview", ("33-cube", settings)
            raise ValueError("refinement failed")

        runtime = self.runtime()
        self.register_lut_lane(runtime, lambda settings, _: PolledJob(steps(settings)))
        source = object()
        runtime.request(source, "A", "A", lane="lut")
        self.wait_host_work(runtime)
        self.assertTrue(runtime.pump_main_thread())
        self.assertTrue(runtime.pump_main_thread())
        self.wait_settled(runtime, source)
        self.assertEqual(self.loop_read(runtime, lambda: (
            len(runtime._publications),
            sum(len(slots) for slots in runtime._publications.values()),
        )), (1, 2))
        result = runtime.collect()
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0].error, ValueError)
        self.assertEqual(result[0].signature, "A")

    def test_forget_retires_uncollected_receipts_before_source_key_reuse(self):
        runtime = self.runtime(lambda settings: settings)
        source = object()
        runtime.request(source, "A", "A")
        self.wait_settled(runtime, source)
        runtime.forget(source)
        runtime.request(source, "B", "B")
        result = runtime.wait()
        self.assertEqual(self.outcomes(result), ((source, "B", "B", None),))

    def test_equal_settings_with_mode_change_queue_distinct_preparation(self):
        calls = []

        def create_job(settings, progressive):
            calls.append(progressive)
            if progressive:
                return PolledJob((("preview", ("33-cube", settings)),))
            return PolledJob((("full", ("65-cube", settings)),))

        runtime = self.runtime()
        self.register_lut_lane(runtime, create_job)
        source = object()
        runtime.request(source, "same", "same", lane="lut", progressive=True)
        self.wait_host_work(runtime)
        self.assertTrue(runtime.pump_main_thread())
        self.assertEqual(runtime.collect()[0].quality, "preview")
        runtime.request(source, "same", "same", lane="lut", progressive=False)
        state = self.loop_read(
            runtime, lambda: next(iter(runtime._records.values())).state
        )
        self.assertNotEqual(state.running_signature, state.desired_signature)
        self.assertEqual(calls, [True])
        latest = runtime.wait()
        self.assertEqual(self.outcomes(latest),
                         ((source, "same", ("65-cube", "same"), None),))
        self.assertFalse(latest[0].progressive)
        self.assertEqual(calls, [True, False])

    def test_final_only_demand_suppresses_inflight_preview_for_same_settings(self):
        calls = []

        def create_job(settings, progressive):
            calls.append(progressive)
            if progressive:
                return PolledJob((None, ("preview", ("33-cube", settings))))
            return PolledJob((("full", ("65-cube", settings)),))

        runtime = self.runtime()
        self.register_lut_lane(runtime, create_job)
        source = object()
        runtime.request(source, "same", "same", lane="lut", progressive=True)
        self.wait_host_work(runtime)
        self.assertTrue(runtime.pump_main_thread())
        self.assertEqual(calls, [True])
        runtime.request(source, "same", "same", lane="lut", progressive=False)
        self.assertTrue(runtime.pump_main_thread())
        self.assertEqual(runtime.collect(), ())

        result = runtime.wait()
        self.assertEqual(self.outcomes(result),
                         ((source, "same", ("65-cube", "same"), None),))
        self.assertFalse(result[0].progressive)
        self.assertEqual(calls, [True, False])

    def test_returning_to_running_signature_does_not_prepare_twice(self):
        started, release = threading.Event(), threading.Event()
        calls = []

        def prepare(settings):
            calls.append(settings)
            started.set()
            self.assertTrue(release.wait(10))
            return settings

        runtime = self.runtime(prepare)
        self.addCleanup(release.set)
        source = object()
        runtime.request(source, "A", "A")
        self.wait_started(started)
        runtime.request(source, "B", "B")
        runtime.request(source, "A", "A")
        release.set()
        self.assertEqual(self.outcomes(runtime.wait()), ((source, "A", "A", None),))
        self.assertEqual(calls, ["A"])

    def test_obsolete_failure_starts_latest_without_publishing_failure(self):
        started_a, started_c = threading.Event(), threading.Event()
        release_a, release_c = threading.Event(), threading.Event()
        calls = []

        def prepare(settings):
            calls.append(settings)
            if settings == "A":
                started_a.set()
                self.assertTrue(release_a.wait(10))
                raise ValueError("obsolete preparation failed")
            started_c.set()
            self.assertTrue(release_c.wait(10))
            return settings

        runtime = self.runtime(prepare)
        self.addCleanup(release_a.set)
        self.addCleanup(release_c.set)
        source = object()
        runtime.request(source, "A", "A")
        self.wait_started(started_a)
        runtime.request(source, "B", "B")
        runtime.request(source, "C", "C")
        release_a.set()
        self.wait_started(started_c)
        self.assertEqual(runtime.collect(), ())
        release_c.set()
        self.assertEqual(self.outcomes(runtime.wait()), ((source, "C", "C", None),))
        self.assertEqual(calls, ["A", "C"])

    def test_current_failure_waits_for_an_explicit_retry(self):
        calls = []

        def prepare(settings):
            calls.append(settings)
            if len(calls) == 1:
                raise ValueError("current preparation failed")
            return settings

        runtime = self.runtime(prepare)
        source = object()
        runtime.request(source, "A", "A")
        result = runtime.wait()
        self.assertEqual((result[0].source, result[0].signature, result[0].prepared),
                         (source, "A", None))
        self.assertIsInstance(result[0].error, ValueError)
        self.assertEqual(result[0].quality, "full")
        self.assertFalse(runtime.pending)
        self.assertEqual(runtime.wait(), ())
        self.assertEqual(calls, ["A"])
        runtime.request(source, "A", "A")
        self.assertEqual(self.outcomes(runtime.wait()), ((source, "A", "A", None),))
        self.assertEqual(calls, ["A", "A"])

    def test_shared_failure_keeps_the_originating_playback_session(self):
        started, joined, release = (threading.Event() for _ in range(3))
        failure = ValueError("shared preparation failed")

        def observer(event, **fields):
            if event == "preparation_reuse" and fields["kind"] == "inflight":
                joined.set()

        def prepare(_payload):
            started.set()
            self.assertTrue(release.wait(10))
            raise failure

        runtime = self.runtime(prepare, on_event=observer)
        self.addCleanup(release.set)
        first, second = object(), object()
        runtime.request(first, "same", 42, playback_session=1)
        self.wait_started(started)
        runtime.request(second, "same", 42, playback_session=2)
        self.wait_started(joined)
        release.set()

        publications = runtime.wait()
        self.assertEqual({item.source: item.playback_session for item in publications},
                         {first: 1, second: 1})
        self.assertTrue(all(item.error is failure for item in publications))

    def test_equal_sources_share_work_and_collected_result_remains_reusable(self):
        started, release = threading.Event(), threading.Event()
        calls = []
        prepared = object()

        def prepare(settings):
            calls.append(settings)
            started.set()
            self.assertTrue(release.wait(10))
            return prepared

        runtime = self.runtime(prepare)
        self.addCleanup(release.set)
        first, second = object(), object()
        runtime.request(first, "shared", 42)
        self.wait_started(started)
        runtime.request(second, "shared", 42)
        self.assertEqual(self.loop_read(runtime, lambda: (
            len(runtime._tasks), len(runtime._jobs)
        )), (2, 1))
        release.set()
        results = runtime.wait()
        self.assertEqual({item.source for item in results}, {first, second})
        self.assertTrue(all(item.prepared is prepared and item.error is None for item in results))
        runtime.request(first, "shared", 42)
        self.assertEqual(self.outcomes(runtime.wait()), ((first, "shared", prepared, None),))
        self.assertEqual(calls, [42])

    def test_retry_discards_an_undelivered_failure_with_the_same_signature(self):
        retry_started, release_retry = threading.Event(), threading.Event()
        calls = []

        def prepare(settings):
            calls.append(settings)
            if len(calls) == 1:
                raise ValueError("first attempt failed")
            retry_started.set()
            self.assertTrue(release_retry.wait(10))
            return settings

        runtime = self.runtime(prepare)
        self.addCleanup(release_retry.set)
        source = object()
        runtime.request(source, "A", "A")

        async def wait_for_failure_publication():
            while True:
                with runtime._lock:
                    subscription = runtime._sources[source]
                    publication = runtime._publications.get(subscription, {}).get("error")
                    if publication is not None and publication.error is not None:
                        return
                await asyncio.sleep(0)
        asyncio.run_coroutine_threadsafe(
            wait_for_failure_publication(), runtime.loop
        ).result(10)
        runtime.request(source, "A", "A")
        self.wait_started(retry_started)
        self.assertEqual(runtime.collect(), ())
        release_retry.set()
        self.assertEqual(self.outcomes(runtime.wait()), ((source, "A", "A", None),))
        self.assertEqual(calls, ["A", "A"])

    def test_return_to_last_success_uses_cache_after_active_preparation_retires(self):
        started_b, release_b = threading.Event(), threading.Event()
        calls = []

        def prepare(settings):
            calls.append(settings)
            if settings == "B":
                started_b.set()
                self.assertTrue(release_b.wait(10))
            return settings

        runtime = self.runtime(prepare)
        self.addCleanup(release_b.set)
        source = object()
        runtime.request(source, "A", "A")
        self.assertEqual(self.outcomes(runtime.wait()), ((source, "A", "A", None),))
        runtime.request(source, "B", "B")
        self.wait_started(started_b)
        runtime.request(source, "A", "A")
        release_b.set()
        self.assertEqual(self.outcomes(runtime.wait()), ((source, "A", "A", None),))
        self.assertEqual(calls, ["A", "B"])

    def test_forgotten_subscription_cannot_publish_into_reused_source_key(self):
        started_a, started_b = threading.Event(), threading.Event()
        release_a, release_b = threading.Event(), threading.Event()

        def prepare(settings):
            if settings == "A":
                started_a.set()
                self.assertTrue(release_a.wait(10))
            else:
                started_b.set()
                self.assertTrue(release_b.wait(10))
            return settings

        runtime = self.runtime(prepare)
        self.addCleanup(release_a.set)
        self.addCleanup(release_b.set)
        source = object()
        runtime.request(source, "A", "A")
        self.wait_started(started_a)
        with runtime._lock:
            previous_subscription = runtime._sources[source]
        runtime.forget(source)
        runtime.request(source, "B", "B")
        release_a.set()
        self.wait_started(started_b)

        async def wait_for_previous_retirement():
            while previous_subscription in runtime._records:
                await asyncio.sleep(0)
        asyncio.run_coroutine_threadsafe(
            wait_for_previous_retirement(), runtime.loop
        ).result(10)
        self.assertEqual(runtime.collect(), ())
        release_b.set()
        self.assertEqual(self.outcomes(runtime.wait()), ((source, "B", "B", None),))

    def test_shutdown_waits_for_physical_work_and_drops_the_successor(self):
        started, release = threading.Event(), threading.Event()
        calls = []

        def prepare(settings):
            calls.append(settings)
            started.set()
            self.assertTrue(release.wait(10))
            return settings

        runtime = self.runtime(prepare)
        self.addCleanup(release.set)
        source = object()
        runtime.request(source, "A", "A")
        self.wait_started(started)
        runtime.request(source, "B", "B")
        closing = asyncio.run_coroutine_threadsafe(runtime.aclose(), runtime.loop)

        async def wait_for_fence():
            while not runtime.closed:
                await asyncio.sleep(0)
        asyncio.run_coroutine_threadsafe(wait_for_fence(), runtime.loop).result(10)
        self.assertFalse(closing.done())
        with self.assertRaisesRegex(RuntimeError, "closed"):
            runtime.request(source, "C", "C")
        release.set()
        closing.result(10)
        runtime.close()
        self.assertEqual(calls, ["A"])
        self.assertEqual(runtime.collect(), ())
        self.assertFalse(runtime._thread.is_alive())
        self.assertFalse(runtime.pending)

    def test_shutdown_yields_for_completed_task_retirement_callback(self):
        runtime = self.runtime(lambda _payload: None)
        finished, shutdown = threading.Event(), []

        async def completed():
            return None

        def complete_before_shutdown():
            task = runtime.loop.create_task(completed())
            runtime._tasks.add(task)
            task.add_done_callback(runtime._task_done)
            # The task step runs first; its done callback is queued behind the
            # shutdown step, leaving a completed task temporarily in the set.
            runtime._shutdown_task = runtime.loop.create_task(runtime._shutdown())
            runtime._shutdown_task.add_done_callback(lambda _task: finished.set())
            shutdown.append(runtime._shutdown_task)

        runtime.loop.call_soon_threadsafe(complete_before_shutdown)
        self.assertTrue(finished.wait(10), "shutdown starved the task retirement callback")
        shutdown[0].result()
        self.assertFalse(runtime._tasks)


if __name__ == "__main__":
    unittest.main()
