"""Verify the vectorscope's installed analysis and receipt decisions."""

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
import importlib
from importlib.resources import files
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np


class ImmediateExecutor:
    """Keep scalar runtime tests deterministic; async behavior has focused tests."""

    def __init__(self, **_options):
        pass

    def submit(self, function, *args, **kwargs):
        future = Future()
        try:
            future.set_result(function(*args, **kwargs))
        except BaseException as error:
            future.set_exception(error)
        return future

    def shutdown(self, wait=True, cancel_futures=False):
        return None


class PendingExecutor:
    """Hold each worker call until the test chooses to complete it."""

    def __init__(self):
        self.futures = []
        self.calls = []

    def submit(self, function, *args, **kwargs):
        future = Future()
        self.futures.append(future)
        self.calls.append(lambda: function(*args, **kwargs))
        return future

    def complete(self):
        result = self.calls[-1]()
        self.futures[-1].set_result(result)
        return result.value

    def shutdown(self, wait=True, cancel_futures=False):
        return None


class VectorscopeTests(unittest.TestCase):
    FRAME = (91, 1, 0.)

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="pg-vectorscope-unit-")
        cls.addClassCleanup(directory.cleanup)
        package_name = "vectorscope_test_extension"
        package = Path(directory.name) / package_name
        with zipfile.ZipFile(files("tests.perceptual_grade_blender") / "extension.zip") as archive:
            archive.extractall(package)
        sys.path.insert(0, directory.name)
        cls.addClassCleanup(sys.path.remove, directory.name)
        scope = package_name + ".features.vectorscope."
        cls.policy = importlib.import_module(scope + "policy.scope")
        cls.ownership = importlib.import_module(package_name + ".policy.capture_ownership")
        cls.runtime = importlib.import_module(scope + "runtime")
        cls.thread_pool_executor = cls.runtime.ThreadPoolExecutor
        cls.runtime.ThreadPoolExecutor = ImmediateExecutor
        cls.scheduler = importlib.import_module(package_name + ".runtime.scheduler").WorkScheduler
        cls.analysis = importlib.import_module(scope + "analysis")
        cls.appearance_scope = importlib.import_module(scope + "appearance_scope")
        cls.output_scope = importlib.import_module(scope + "output_scope")
        cls.warp_geometry = importlib.import_module(scope + "warp_geometry")
        cls.tone_scope = importlib.import_module(scope + "tone_scope")
        cls.warp_scope = importlib.import_module(scope + "warp_scope")
        cls.white_drag = importlib.import_module(scope + "white_drag")
        cls.kernel = importlib.import_module(package_name + ".kernel")
        cls.peaks = (1000.,)

    def setUp(self):
        self._grade_settings = self.kernel.Settings()

    def test_stage_analysis_only_builds_requested_plot_data(self):
        pixels = np.array([[[.18, .12, .08, 1.], [.42, .2, .1, .5]],
                           [[.04, .03, .02, 1.], [.8, .7, .6, 0.]]], dtype=np.float32)
        settings = self.kernel.Settings()
        tone = self.runtime._analyze_pixels(settings, pixels, stage="TONE").value
        self.assertIsNone(tone.vectorscope)
        self.assertIsNotNone(tone.tone_histogram)
        self.assertIsNotNone(tone.appearance)
        self.assertIsNone(tone.warp)
        self.assertIsNone(tone.output)

        warp = self.runtime._analyze_pixels(settings, pixels, stage="WARP").value
        self.assertIsNone(warp.vectorscope)
        self.assertIsNone(warp.tone_histogram)
        self.assertIsNone(warp.appearance)
        self.assertIsNotNone(warp.warp)
        self.assertIsNone(warp.output)

    def test_cached_grade_prefix_matches_complete_grade(self):
        pixels = np.array([[[.18, .12, .08, 1.], [.42, .2, .1, .5]],
                           [[.04, .03, .02, 1.], [.8, .7, .6, 0.]]], dtype=np.float32)
        cache = self.runtime._AnalysisCache()
        identity = ("capture", 3, 7)
        cache.use_source(identity)
        initial = self.kernel.Settings()
        actual, _grade = self.runtime._prepared_grade_rgb(
            initial, pixels.astype(np.float64), cache, identity,
        )
        expected = self.kernel.prepare(initial).forward_rgb(pixels.astype(np.float64))
        np.testing.assert_array_equal(actual, expected)

        changed_appearance = replace(
            initial, appearance=replace(initial.appearance, saturation_stops=.4,
                                        shadow_saturation=.5, highlight_saturation=-.6),
            tone=replace(initial.tone, white_contrast=.8, merged_black_level=.5),
            toning=replace(initial.toning, targets=((.3, -.6),) * 5),
        )
        actual, _grade = self.runtime._prepared_grade_rgb(
            changed_appearance, pixels.astype(np.float64), cache, identity,
        )
        expected = self.kernel.prepare(changed_appearance).forward_rgb(pixels.astype(np.float64))
        np.testing.assert_array_equal(actual, expected)

        changed_output_only = changed_appearance
        repeated, _grade = self.runtime._prepared_grade_rgb(
            changed_output_only, pixels.astype(np.float64), cache, identity,
        )
        self.assertIs(repeated, actual)
        self.assertLessEqual(cache.bytes, cache.byte_limit)

    def test_chart_compression_preserves_rgb_and_all_three_live_plots(self):
        rng = np.random.default_rng(37)
        pixels = rng.uniform(-.2, 1.5, (12, 13, 4))
        pixels[..., 3] = rng.uniform(.1, 1., pixels.shape[:2])
        pixels[0, :3] = ((-.2, -.5, -.8, .4), (0., 0., 0., 1.), (.18, .18, .18, 1.))
        for space in ("Linear Rec.709", "Linear Rec.2020", "ACEScg"):
            settings = self.kernel.Settings(
                space=space, linear=self.kernel.LinearSettings(exposure=.25),
                tone=self.kernel.ToneSettings(midtone_contrast=.35),
                warp=self.kernel.Warp6Settings(radial_density=(20., 0., 0., 0., 0., 0.)),
                toning=self.kernel.ToningSettings(targets=((.6, -.3),) * 5),
                appearance=self.kernel.AppearanceSettings(saturation_stops=.25),
            )
            grade = self.kernel.prepare(settings)
            cache = self.runtime._AnalysisCache()
            cache.use_source(1)
            chart = self.runtime._prepared_grade_chart(settings, pixels, cache, 1, grade, None)
            original = chart.copy()
            self.assertFalse(chart.flags.writeable)
            for output in (self.kernel.OutputSettings(), self.kernel.OutputSettings(compression_reach=0.),
                           self.kernel.OutputSettings(compression_enabled=False),
                           self.kernel.OutputSettings(protection=0., compression_density=-.6),
                           self.kernel.OutputSettings(protection=.4, compression_reach=.65, compression_density=1.),
                           self.kernel.OutputSettings(clip_negative=True)):
                with self.subTest(space=space, output=output):
                    rgb = self.kernel.output_rgb(grade.forward_rgb(pixels), output, space)
                    if not output.clip_negative:
                        mapped = self.runtime._mapped_chart(chart, output, space)
                        np.testing.assert_allclose(grade._decode(mapped), rgb[..., :3],
                                                   rtol=1.e-10, atol=1.e-11)
                        np.testing.assert_allclose(mapped, grade.appearance_from_rgb(rgb)[..., :3],
                                                   rtol=1.e-9, atol=1.e-8)
                    for stage in ("TONE", "WARP", "LINEAR"):
                        actual = self.runtime._analyze_pixels(
                            settings, pixels, output_settings=output, stage=stage,
                            cache=cache, source_identity=1,
                        ).value
                        reference = self.runtime._analyze_pixels(
                            settings, rgb, stage=stage, final_pixels=True,
                        ).value
                        if stage == "TONE":
                            np.testing.assert_array_equal(actual.tone_histogram, reference.tone_histogram)
                            np.testing.assert_allclose(actual.appearance.rgba, reference.appearance.rgba,
                                                       atol=1.e-6)
                        elif stage == "WARP":
                            np.testing.assert_allclose(actual.warp, reference.warp, atol=1.e-6)
                        else:
                            np.testing.assert_allclose(actual.vectorscope, reference.vectorscope, atol=1.e-6)
                    np.testing.assert_array_equal(chart, original)
                    self.assertLessEqual(cache.bytes, cache.byte_limit)

    def test_tone_avoids_decode_and_warp_only_decodes_the_tint(self):
        settings = self.kernel.Settings(tone=self.kernel.ToneSettings(midtone_contrast=.3))
        pixels = np.array([[[.9, .2, -.1, 1.], [.2, .1, .4, .5]]])
        typ = type(self.kernel.prepare(settings))
        decode = typ._decode
        with (patch.object(typ, "_decode", autospec=True, side_effect=decode) as calls,
              patch.object(typ, "appearance_from_rgb", side_effect=AssertionError("extra encode"))):
            self.runtime._analyze_pixels(settings, pixels, stage="TONE")
            calls.assert_not_called()
            self.runtime._analyze_pixels(settings, pixels, stage="WARP")
            calls.assert_called_once()

    def test_shared_tone_features_preserve_both_plot_reductions(self):
        appearance = np.array([[[32., 4., -2., 1.], [51., -1., 3., .5]],
                               [[81., 2., 1., 0.], [118., 8., -4., 1.]]],
                              dtype=np.float64)
        tone = self.kernel.ToneSettings()
        shared = self.appearance_scope.features(appearance)
        np.testing.assert_array_equal(
            self.tone_scope.histogram(appearance, tone),
            self.tone_scope.histogram(appearance, tone, shared=shared),
        )
        peak = self.tone_scope.peak_j(tone)
        expected = self.appearance_scope.analyze(appearance, peak)
        actual = self.appearance_scope.analyze(appearance, peak, shared=shared)
        self.assertTrue(np.isfinite(actual.rgba).all())
        self.assertGreater(actual.rgba[..., 3].max(), 0.)
        np.testing.assert_array_equal(actual.rgba, expected.rgba)

    def make_runtime(self, snapshot_scope, working_space, **options):
        options.setdefault("grade_settings", self.grade_settings)
        return self.runtime.ScopeRuntime(snapshot_scope, working_space, **options)

    def grade_settings(self, _node, *, frame=None, context=None, inspect_output=False):
        return self._grade_settings

    def pending_scope(self, **options):
        executor = PendingExecutor()
        runtime = self.make_runtime(
            Mock(), lambda: "Linear Rec.709", create_job=Mock(),
            analysis_executor=executor, **options,
        )
        runtime.create_job.return_value.retired.return_value = True
        node = self.changed_id(1, "Grade", id_data=self.changed_id(100, "CompositorNodeTree"),
                               pg_use_bake=False, mute=False)
        route = {"owner_kind": "compositor", "capture_signature": "frame",
                 "source_signature": "source"}
        pixels = np.array([[[.23, .21, .19, 1.], [.42, .2, .1, .5]]], dtype=np.float32)
        self.enterContext(patch.object(self.runtime.routes, "describe_vectorscope",
                                       return_value=route))
        capture = self.enterContext(patch.object(self.runtime, "capture_loaded_image",
                                                 return_value=pixels))
        return runtime, node, executor, route, capture

    def observe(self, runtime, node, *, key=1, tone=None, dragging=False, frame=None):
        if tone is not None:
            self._grade_settings = replace(self._grade_settings, tone=tone)
        runtime.grade_settings = self.grade_settings
        return runtime.observe_editor(
            key, None, node, frame=self.FRAME if frame is None else frame,
            stage="LINEAR" if tone is None else "TONE", dragging=dragging,
        )

    def observe_appearance(self, runtime, node, *, key=1, dragging=False, frame=None,
                           tone=None):
        if tone is not None:
            self._grade_settings = replace(self._grade_settings, tone=tone)
        runtime.grade_settings = self.grade_settings
        state = runtime.observe_editor(
            key, None, node, frame=self.FRAME if frame is None else frame,
            stage="TONE", dragging=dragging,
        )
        return self.appearance_result(state)

    def observe_warp(self, runtime, node, *, key=1, frame=None):
        runtime.grade_settings = self.grade_settings
        return runtime.observe_editor(
            key, None, node, frame=self.FRAME if frame is None else frame,
            stage="WARP", dragging=False,
        )

    def observe_output(self, runtime, node, *, key=1, frame=None, affected_only=False):
        runtime.grade_settings = self.grade_settings
        return runtime.observe_editor(
            key, None, node, frame=self.FRAME if frame is None else frame,
            stage="OUTPUT", dragging=False, affected_only=affected_only,
        )

    @staticmethod
    def input_result(state):
        plot = state.rgba if state.rgba is not None else state.tone_histogram
        return plot, state.status, state.error

    @staticmethod
    def appearance_result(state):
        return state.appearance, state.appearance_status, state.appearance_error

    def test_request_and_capture_receipts_are_scalar_policy_decisions(self):
        state = self.policy.initial_state()
        request = self.policy.step(state, self.policy.Event(
            "request", capture_signature="frame one", source_signature="source",
            analysis_signature="analysis", revision=4,
        ))
        self.assertTrue(request.effects.enqueue)
        generation = request.state.scope.generation
        scheduled = self.policy.step(request.state, self.policy.Event(
            "schedule", ticket_generation=generation,
        ))
        self.assertTrue(scheduled.effects.start)
        self.assertTrue(scheduled.state.scheduler.busy)
        started = self.policy.step(scheduled.state, self.policy.Event(
            "started", ticket_generation=generation,
        ))
        completed = self.policy.step(started.state, self.policy.Event(
            "capture_result", ticket_generation=generation, success=True, revision=4,
        ))
        self.assertTrue(completed.effects.publish)
        self.assertTrue(completed.effects.retain_samples)
        self.assertFalse(completed.state.scheduler.busy)
        self.assertEqual(
            self.policy.status(completed.state.scope, 4, True).status, "current",
        )

    def test_derived_grade_evaluation_is_current_without_capture_queue(self):
        state = self.policy.new_appearance()
        requested, effects = self.policy.appearance_step(state, self.policy.AppearanceEvent(
            "request", capture_signature="input",
            analysis_signature="grade one", source_generation=1, analysis_generation=1, revision=1,
        ))
        self.assertEqual(effects.action, "evaluate")
        generation = requested.generation
        completed, effects = self.policy.appearance_step(requested, self.policy.AppearanceEvent(
            "result", ticket_generation=generation,
            capture_signature="input",
            analysis_signature="grade one", source_generation=1,
            analysis_generation=1, revision=1, success=True,
        ))
        self.assertEqual(effects.action, "publish")
        self.assertEqual(
            self.policy.appearance_status(completed, 1).status, "current",
        )

    def test_stale_derived_result_publishes_as_retained_until_latest_result(self):
        state = self.policy.new_appearance()
        first, _ = self.policy.appearance_step(state, self.policy.AppearanceEvent(
            "request", capture_signature="input",
            analysis_signature="grade one", source_generation=7,
            analysis_generation=1, revision=1,
        ))
        second, _ = self.policy.appearance_step(first, self.policy.AppearanceEvent(
            "request", capture_signature="input",
            analysis_signature="grade two", source_generation=7,
            analysis_generation=2, revision=2,
        ))
        stale, effects = self.policy.appearance_step(second, self.policy.AppearanceEvent(
            "result", ticket_generation=second.generation,
            capture_signature="input",
            analysis_signature="grade one", source_generation=7,
            analysis_generation=1, revision=2, success=True,
        ))
        self.assertEqual(effects.action, "publish")
        self.assertEqual(stale.published_analysis_generation, 1)
        self.assertEqual(stale.display, "retained")
        input_state = self.policy.ScopeState(
            generation=1,
            capture_signature="input", source_signature="source",
            source_generation=1, revision=1, published_capture_generation=1,
            published_for_demand=True,
        )
        readout = self.policy.project(
            input_state, stale, True, True, True, True, 1, 2,
        )
        self.assertEqual(readout.appearance_status, "retained")
        self.assertTrue(readout.appearance_show_plot)

        latest, effects = self.policy.appearance_step(stale, self.policy.AppearanceEvent(
            "result", ticket_generation=second.generation,
            capture_signature="input",
            analysis_signature="grade two", source_generation=7,
            analysis_generation=2, revision=2, success=True,
        ))
        self.assertEqual(effects.action, "publish")
        self.assertEqual(latest.display, "current")
        self.assertEqual(latest.generation, second.generation)

        _, effects = self.policy.appearance_step(latest, self.policy.AppearanceEvent(
            "result", ticket_generation=second.generation,
            capture_signature="input",
            analysis_signature="grade one", source_generation=7,
            analysis_generation=1, revision=2, success=True,
        ))
        self.assertIsNone(effects.action)

        changed_source, _ = self.policy.appearance_step(latest, self.policy.AppearanceEvent(
            "request", capture_signature="new input",
            analysis_signature="grade three", source_generation=8,
            analysis_generation=3, revision=3,
        ))
        _, effects = self.policy.appearance_step(changed_source, self.policy.AppearanceEvent(
            "result", ticket_generation=changed_source.generation,
            capture_signature="input",
            analysis_signature="grade two", source_generation=7,
            analysis_generation=2, revision=3, success=True,
        ))
        self.assertIsNone(effects.action)

    def test_derived_failure_is_visible_and_not_current(self):
        state = self.policy.new_appearance()
        requested, effects = self.policy.appearance_step(state, self.policy.AppearanceEvent(
            "request", capture_signature="input",
            analysis_signature="grade one", source_generation=1, analysis_generation=1, revision=1,
        ))
        self.assertEqual(effects.action, "evaluate")
        failed, effects = self.policy.appearance_step(requested, self.policy.AppearanceEvent(
            "result", ticket_generation=requested.generation,
            capture_signature="input",
            analysis_signature="grade one", source_generation=1, analysis_generation=1, revision=1,
            error="GPU unavailable", success=False,
        ))
        self.assertIsNone(effects.action)
        readout = self.policy.appearance_status(failed, 1)
        self.assertEqual((readout.status, readout.error, readout.show_plot),
                         ("error", "GPU unavailable", False))

    def test_superseded_capture_can_publish_only_as_lagging_same_source(self):
        state = self.policy.initial_state()
        first = self.policy.step(state, self.policy.Event(
            "request", capture_signature="frame one", source_signature="source",
            analysis_signature="analysis one", revision=1,
        ))
        generation = first.state.scope.generation
        active = self.policy.step(first.state, self.policy.Event(
            "schedule", ticket_generation=generation,
        ))
        latest = self.policy.step(active.state, self.policy.Event(
            "request", capture_signature="frame two", source_signature="source",
            analysis_signature="analysis two", revision=2,
        ))
        result = self.policy.step(latest.state, self.policy.Event(
            "capture_result", ticket_generation=generation, success=True,
            revision=1, allow_lagging=True,
        ))
        self.assertTrue(result.effects.publish)
        self.assertTrue(result.effects.retain_samples)
        self.assertFalse(result.state.scope.published_for_demand)
        self.assertEqual(
            self.policy.status(result.state.scope, 2, True).status, "updating",
        )

    def test_same_source_grade_refresh_projects_retained_appearance(self):
        state = self.policy.initial_state()
        requested = self.policy.step(state, self.policy.Event(
            "request", capture_signature="appearance one", source_signature="source",
            analysis_signature="grade one", revision=1,
        ))
        generation = requested.state.scope.generation
        started = self.policy.step(requested.state, self.policy.Event(
            "schedule", ticket_generation=generation,
        ))
        started = self.policy.step(started.state, self.policy.Event(
            "started", ticket_generation=generation,
        ))
        complete = self.policy.step(started.state, self.policy.Event(
            "capture_result", ticket_generation=generation, success=True, revision=1,
        ))
        appearance = self.policy.AppearanceState(
            generation=1, source_generation=1, desired_analysis_generation=1,
            capture_signature="appearance one", analysis_signature="grade one",
            revision=1, published_analysis_generation=1, display="current",
        )
        replacement, _ = self.policy.appearance_step(appearance, self.policy.AppearanceEvent(
            "request", "appearance two", "grade two", 1, 2, revision=2,
        ))
        readout = self.policy.project(
            complete.state.scope, replacement, True, True, True, True, 1, 2,
        )
        self.assertEqual(readout.appearance_status, "retained")
        self.assertTrue(readout.appearance_show_plot)

        replacement_source, _ = self.policy.appearance_step(replacement, self.policy.AppearanceEvent(
            "request", "appearance three", "grade two", 3, 3, revision=3,
        ))
        changed_input = self.policy.step(complete.state, self.policy.Event(
            "request", capture_signature="frame two", source_signature="source two",
            analysis_signature="analysis two", revision=3,
        ))
        readout = self.policy.project(
            changed_input.state.scope, replacement_source,
            True, True, True, True, 1, 3,
        )
        self.assertEqual(readout.appearance_status, "updating")
        self.assertTrue(readout.appearance_show_plot)

    def test_derived_refresh_retains_old_trace_while_new_grade_is_pending(self):
        requested, _ = self.policy.appearance_step(self.policy.new_appearance(), self.policy.AppearanceEvent(
            "request", capture_signature="input",
            analysis_signature="grade one", source_generation=1, analysis_generation=1, revision=3,
        ))
        completed, _ = self.policy.appearance_step(requested, self.policy.AppearanceEvent(
            "result", ticket_generation=requested.generation,
            capture_signature="input",
            analysis_signature="grade one", source_generation=1,
            analysis_generation=1, revision=3, success=True,
        ))
        replacement, _ = self.policy.appearance_step(completed, self.policy.AppearanceEvent(
            "request", capture_signature="input",
            analysis_signature="grade two", source_generation=1, analysis_generation=2, revision=4,
        ))
        input_state = replace(
            self.policy.ScopeState(), generation=1,
            capture_signature="input", source_signature="source",
            source_generation=1, revision=3, published_capture_generation=1,
            published_for_demand=True,
        )
        readout = self.policy.project(
            input_state, replacement,
            True, True, True, True, 3, 4,
        )
        self.assertEqual(readout.appearance_status, "retained")
        self.assertTrue(readout.appearance_show_plot)

    def test_redraw_between_tone_publications_cannot_promote_the_previous_plot(self):
        p = self.policy
        source = p.step(p.initial_state(), p.Event(
            "request", capture_signature="pixels", source_signature="input",
            analysis_signature="warm", cache_available=True, revision=1,
        )).state
        request = p.AppearanceEvent("request", "pixels", "warm", 1, 1, revision=1)
        pending, evaluate = p.appearance_step(p.new_appearance(), request)
        self.assertEqual(evaluate.action, "evaluate")
        warm, published = p.appearance_step(
            pending, replace(request, kind="result", ticket_generation=1, success=True),
        )
        self.assertEqual(published.action, "publish")
        before = p.project(source.scope, warm, True, True, True, True, 1, 1)
        self.assertEqual(before.appearance_status, "current")
        replacement = p.step(source, p.Event(
            "request", capture_signature="pixels", source_signature="input",
            analysis_signature="cool", cache_available=True, revision=1,
        )).state
        between = p.project(replacement.scope, warm, True, True, True, True, 1, 1)
        self.assertEqual((between.input_status, between.appearance_status), ("current", "retained"))
        self.assertTrue(between.appearance_show_plot)
        newer = replace(request, analysis_signature="cool", analysis_generation=2)
        pending, _ = p.appearance_step(warm, newer)
        cool, _ = p.appearance_step(
            pending, replace(newer, kind="result", ticket_generation=2, success=True),
        )
        after = p.project(replacement.scope, cool, True, True, True, True, 1, 1)
        self.assertEqual(after.appearance_status, "current")

    def test_appearance_requires_complete_receipts_and_cannot_reopen_an_old_ticket(self):
        p = self.policy
        request = p.AppearanceEvent("request", "pixels", "grade", 4, 6, revision=5, ready=False)
        pending, effects = p.appearance_step(p.new_appearance(), request)
        self.assertIsNone(effects.action)
        ready = replace(request, ready=True)
        active, effects = p.appearance_step(pending, ready)
        self.assertEqual(effects.action, "evaluate")
        self.assertEqual(p.appearance_step(active, ready), (active, p.AppearanceEffects()))
        result = replace(ready, kind="result", ticket_generation=active.generation, success=True)
        for invalid in (replace(result, analysis_generation=None), replace(result, revision=4),
                        replace(result, source_generation=None), replace(result, analysis_generation=7)):
            self.assertEqual(p.appearance_step(active, invalid), (active, p.AppearanceEffects()))
        shown, _ = p.appearance_step(active, result)
        for kind in ("release", "reset", "playback_end", "unavailable"):
            with self.subTest(kind=kind):
                cleared, effects = p.appearance_step(shown, p.AppearanceEvent(kind))
                self.assertEqual(effects.action, None if kind == "playback_end" else "clear")
                self.assertEqual(cleared.display, "retained" if kind == "playback_end" else None)
                reopened, _ = p.appearance_step(cleared, ready)
                self.assertEqual(p.appearance_step(reopened, result), (reopened, p.AppearanceEffects()))

    def test_stale_receipts_and_waiting_scopes_cannot_start(self):
        state = self.policy.initial_state()
        requested = self.policy.step(state, self.policy.Event(
            "request", capture_signature="waiting", source_signature="source",
            analysis_signature="analysis", ready=False,
        ))
        generation = requested.state.scope.generation
        waiting = self.policy.step(requested.state, self.policy.Event(
            "schedule", ticket_generation=generation,
        ))
        self.assertEqual(waiting, self.policy.Transition(requested.state, self.policy.Effects()))
        stale = self.policy.step(requested.state, self.policy.Event(
            "started", ticket_generation=generation,
        ))
        self.assertEqual(stale, self.policy.Transition(requested.state, self.policy.Effects()))

    def test_reset_preserves_active_fence_until_capture_retires(self):
        state = self.policy.initial_state()
        requested = self.policy.step(state, self.policy.Event(
            "request", capture_signature="active", source_signature="source",
            analysis_signature="analysis",
        ))
        generation = requested.state.scope.generation
        scheduled = self.policy.step(requested.state, self.policy.Event(
            "schedule", ticket_generation=generation,
        ))
        reset = self.policy.step(scheduled.state, self.policy.Event("reset"))
        self.assertTrue(reset.effects.cancel)
        self.assertEqual(reset.state.scope.active_generation, generation)
        self.assertTrue(reset.state.scheduler.busy)

    def assert_no_demands(self, runtime):
        for key in runtime.scope_states:
            self.assertIsNone(runtime.demand(key))

    def test_runtime_queue_is_fifo_and_coalesces_queued_editor_demand(self):
        runtime = self.make_runtime(
            lambda _route: None,
            lambda: None,
            create_job=Mock(),
        )
        runtime._dispatch(1, self.policy.Event(
            "request", capture_signature="first", source_signature="s1",
            analysis_signature="a1",
        ))
        runtime._dispatch(2, self.policy.Event(
            "request", capture_signature="second", source_signature="s2",
            analysis_signature="a2",
        ))
        runtime._dispatch(1, self.policy.Event(
            "request", capture_signature="first latest", source_signature="s1",
            analysis_signature="a1 latest",
        ))
        start = Mock()
        def start_and_ack(ticket):
            start(ticket)
            runtime._dispatch_ticket(ticket, "started")

        runtime._start = start_and_ack
        runtime._schedule_next()
        self.assertEqual(start.call_count, 1)
        self.assertEqual(start.call_args.args[0].key, 1)
        self.assertEqual(start.call_args.args[0].capture_signature, "first latest")
        self.assertEqual(tuple(runtime.queued), (2,))

    def test_reentrant_queue_replacement_and_reopening_have_distinct_turns(self):
        runtime = self.make_runtime(Mock(), Mock(), create_job=Mock())
        request = self.policy.Event(
            "request", capture_signature="same", source_signature="source", ready=False,
        )
        for key in (1, 2, 3):
            runtime._dispatch(key, request)
        visited = []

        def schedule(ticket):
            visited.append((ticket.key, ticket.generation))
            if ticket.key == 1:
                runtime._dispatch(2, self.policy.Event("release"))
                runtime._dispatch(2, request)
                runtime._dispatch(3, replace(request, revision=1))
            return self.policy.Effects()

        with patch.object(runtime, "_schedule_ticket", side_effect=schedule):
            runtime._schedule_next()
        self.assertEqual(visited, [(1, 1), (3, 2)])
        self.assertEqual(tuple(runtime.queued), (1, 3, 2))
        self.assertEqual(runtime.queued[2].ticket, runtime.demand(2))
        self.assertEqual(runtime.queued[2].ticket.generation, 2)

    def test_runtime_queue_removes_released_editor_and_keeps_other_entry(self):
        runtime = self.make_runtime(
            lambda _route: None,
            lambda: None,
            create_job=Mock(),
        )
        runtime._dispatch(1, self.policy.Event(
            "request", capture_signature="first", source_signature="s1",
            analysis_signature="a1",
        ))
        runtime._dispatch(2, self.policy.Event(
            "request", capture_signature="second", source_signature="s2",
            analysis_signature="a2",
        ))
        runtime._dispatch(1, self.policy.Event("release"))
        self.assertNotIn(1, runtime.queued)
        self.assertEqual(tuple(runtime.queued), (2,))

    def test_stale_start_receipt_cannot_remove_reopened_queue_entry(self):
        runtime = self.make_runtime(
            lambda _route: None,
            lambda: None,
            create_job=Mock(),
        )
        runtime._dispatch(1, self.policy.Event(
            "request", capture_signature="first", source_signature="s1",
            analysis_signature="a1",
        ))
        old_ticket = runtime.queued[1].ticket
        runtime._dispatch(1, self.policy.Event("release"))
        runtime._dispatch(1, self.policy.Event(
            "request", capture_signature="reopened", source_signature="s2",
            analysis_signature="a2",
        ))
        current_ticket = runtime.queued[1].ticket
        effects = runtime._dispatch_ticket(old_ticket, "started")
        self.assertEqual(effects, self.policy.Effects())
        self.assertEqual(runtime.queued[1].ticket, current_ticket)
        self.assertEqual(tuple(runtime.queued), (1,))

    def test_reset_removes_all_runtime_queue_entries(self):
        runtime = self.make_runtime(
            lambda _route: None,
            lambda: None,
            create_job=Mock(),
        )
        for key in (1, 2):
            runtime._dispatch(key, self.policy.Event(
                "request", capture_signature=str(key), source_signature="source",
                analysis_signature="analysis",
            ))
        runtime.reset()
        self.assertEqual(runtime.queued, {})
        self.assertTrue(all(state.source_generation is None
                            for state in runtime.scope_states.values()))

    def test_coordinator_admission_blocks_plots_during_recovery(self):
        scheduler = self.scheduler()
        scheduler.set_phase("recovering")
        runtime = self.make_runtime(
            Mock(),
            lambda: 'Linear Rec.709',
            create_job=Mock(),
            scheduler=scheduler,
        )
        node = self.changed_id(1, "Grade", id_data=self.changed_id(100, "CompositorNodeTree"))

        self.assertIsNone(self.observe(runtime, node))
        self.assert_no_demands(runtime)
        self.assertEqual(runtime.queued, {})
        self.assertFalse(scheduler.has_work())

    def test_other_scope_worker_does_not_hide_task_from_shared_scheduler(self):
        scheduler = self.scheduler()
        runtime = self.make_runtime(
            Mock(), lambda: "Linear Rec.709", create_job=Mock(), scheduler=scheduler,
        )
        runtime._dispatch(2, self.policy.Event(
            "request", capture_signature="frame-2", source_signature="source-2",
            analysis_signature="analysis-2",
        ))
        runtime.active = SimpleNamespace(ticket=SimpleNamespace(key=1, generation=1))

        self.assertTrue(runtime._task_ready(2))

    def test_other_scope_analysis_keeps_its_poll_owner_until_retirement(self):
        scheduler = self.scheduler()
        runtime = self.make_runtime(
            Mock(), lambda: "Linear Rec.709", create_job=Mock(), scheduler=scheduler,
        )
        runtime._dispatch(2, self.policy.Event(
            "request", capture_signature="frame-2", source_signature="source-2",
            analysis_signature="analysis-2",
        ))
        runtime.analysis_active = SimpleNamespace(
            ticket=SimpleNamespace(key=1, generation=1),
        )

        self.assertFalse(runtime._task_ready(2))

    def test_coordinator_reuses_samples_only_when_its_plot_task_runs(self):
        pixels = np.ones((2, 2, 4), dtype=np.float32)
        scheduler = self.scheduler()
        runtime = self.make_runtime(
            Mock(),
            lambda: 'Linear Rec.709',
            create_job=Mock(),
            scheduler=scheduler,
        )
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree)
        route = {"owner_kind": "compositor", "capture_signature": "frame",
                 "source_signature": "source"}
        with patch.object(self.runtime.routes, "describe_vectorscope", return_value=route):
            self.observe(runtime, node)
            ticket = runtime.demand(1)
            runtime._remember_samples(ticket.capture_signature, pixels)

            self.assertEqual(self.input_result(self.observe(runtime, node))[1], "updating")
            scheduler.advance()
            trace, status, error = self.input_result(self.observe(runtime, node))

        self.assertEqual((status, error), ("current", None))
        self.assertEqual(trace.shape, (self.analysis.SIZE, self.analysis.SIZE, 4))
        runtime.create_job.assert_not_called()

    def test_evicted_queued_plot_recovers_gpu_and_prerequisites_without_observation(self):
        scheduler = self.scheduler()
        runtime, node, executor, _route, capture = self.pending_scope(
            scheduler=scheduler, consistency_keys=lambda _grades: ("stack",),
        )
        self.observe_appearance(runtime, node)
        ticket = runtime.demand(1)
        runtime._remember_samples(ticket.capture_signature, capture.return_value)
        self.observe_appearance(runtime, node, dragging=True)
        task = runtime._task_key(1)
        self.assertEqual(scheduler.resources(task), ())
        self.assertEqual(scheduler.prerequisites(task), ())
        self.assertTrue(scheduler._tasks[task].interactive_plot)
        scheduler.submit("stack", "consistency", lambda: None)
        runtime.upstream_ready = Mock(return_value=True)
        for index in range(self.runtime.CACHE_LIMIT):
            runtime._remember_samples(str(index), capture.return_value)

        runtime.upstream_ready.assert_not_called()
        self.assertNotIn(ticket.capture_signature, runtime.samples)
        self.assertEqual(scheduler.resources(task), ("gpu",))
        self.assertEqual(scheduler.prerequisites(task), ("stack",))
        self.assertFalse(scheduler._tasks[task].interactive_plot)
        scheduler.advance()
        capture.assert_not_called()
        scheduler.advance()
        runtime.upstream_ready.assert_called()
        capture.assert_called_once()
        executor.complete()
        scheduler.wake(task)
        scheduler.advance()
        self.assertTrue(runtime._scope_state(1).published_for_demand)
        self.assertEqual(runtime.demand(1).generation, ticket.generation)
        self.assertFalse(scheduler.has_work())

    def test_eviction_respects_policy_denial_and_preserves_playback_pins(self):
        scheduler = self.scheduler()
        runtime, node, _executor, _route, capture = self.pending_scope(scheduler=scheduler)
        self.observe(runtime, node)
        ticket = runtime.demand(1)
        runtime._remember_samples(ticket.capture_signature, capture.return_value)
        self.observe(runtime, node)
        task = runtime._task_key(1)
        with patch.object(self.policy, "scheduler_decision",
                          return_value=self.policy.SchedulerDecision()) as decision:
            for index in range(self.runtime.CACHE_LIMIT):
                runtime._remember_samples(str(index), capture.return_value)
        decision.assert_called_once()
        self.assertEqual(scheduler.resources(task), ())
        self.assertFalse(runtime._task_ready(1))
        runtime._remember_samples(ticket.capture_signature, capture.return_value)
        runtime.playback_begin(self.FRAME[0])
        for index in range(self.runtime.CACHE_LIMIT):
            runtime._remember_samples(str(index), capture.return_value)
        self.assertNotIn(ticket.capture_signature, runtime.samples)
        self.assertEqual(scheduler.resources(task), ())
        scheduler.advance()
        self.assertIs(runtime.analysis_active.samples, capture.return_value)
        capture.assert_not_called()

    def test_interactive_cached_tone_edit_prioritizes_its_plot_task(self):
        pixels = np.ones((2, 2, 4), dtype=np.float32)
        scheduler = self.scheduler()
        runtime = self.make_runtime(
            Mock(), lambda: 'Linear Rec.709', create_job=Mock(), scheduler=scheduler,
            analysis_executor=ImmediateExecutor(),
        )
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree)
        route = {"owner_kind": "compositor", "capture_signature": "frame",
                 "source_signature": "source"}
        with patch.object(self.runtime.routes, "describe_vectorscope", return_value=route):
            self.observe_appearance(runtime, node)
            ticket = runtime.demand(1)
            runtime._remember_samples(ticket.capture_signature, pixels)
            scheduler.advance()
            self.assertEqual(self.observe_appearance(runtime, node)[1], "current")

            tone = replace(self._grade_settings.tone, white_contrast=.2)
            self.observe_appearance(runtime, node, tone=tone, dragging=True)

        task = scheduler._tasks[runtime._task_key(1)]
        self.assertTrue(task.interactive_plot)

    def queued_cached_tone(self):
        self.now = 0.
        scheduler = self.scheduler(clock=lambda: self.now)
        runtime, node, executor, _route, capture = self.pending_scope(
            scheduler=scheduler, observe_work=Mock(),
        )
        self.observe_appearance(runtime, node)
        runtime._remember_samples(runtime.demand(1).capture_signature, capture.return_value)
        self.observe_appearance(runtime, node, dragging=True)
        return scheduler, runtime, node, executor, capture

    def pending_cached_tone(self, preview):
        scheduler, runtime, node, executor, capture = self.queued_cached_tone()
        scheduler.submit("grade", "consistency", preview, image_preview=True)
        scheduler.advance()
        self.assertEqual(runtime.analysis_active.source, "cached")
        self.now += .02
        return scheduler, runtime, node, executor, capture

    def draw_drag(self, runtime, node, stage="TONE", *, frame=None, key=1):
        return runtime.display_state(key, node, frame=frame or self.FRAME, stage=stage, draw_drag=True)

    def test_draw_borrows_complete_tone_pair_without_collecting_or_publishing(self):
        scheduler, runtime, node, executor, capture = self.pending_cached_tone(lambda: None)
        old = executor.complete()
        scheduler.advance()
        self.now += .02
        runtime.tone_changed(node)
        self.observe_appearance(runtime, node, dragging=True,
                                tone=replace(self._grade_settings.tone, white_contrast=.2))
        self.assertTrue(runtime.dispatch_cached_drag([runtime.demand(1)], lambda key: True))
        active = runtime.analysis_active
        with patch.object(active.future, "result", side_effect=AssertionError("blocking read")):
            waiting = self.draw_drag(runtime, node)
        self.assertIs(waiting.appearance, old.appearance)
        self.assertIsNone(waiting.preview_ticket)
        result = executor.complete()
        states = runtime.scope_states.copy()
        reservation = runtime.scheduler
        task = scheduler._tasks[runtime._task_key(1)]
        runtime.on_display = Mock()
        with (patch.object(runtime, "_poll_analysis_once") as collect,
              patch.object(runtime, "_dispatch") as dispatch,
              patch.object(runtime, "_dispatch_ticket") as deliver,
              patch.object(self.runtime.routes, "describe_vectorscope") as route,
              patch.object(active.future, "result", wraps=active.future.result) as read):
            for _ in range(2):
                state = self.draw_drag(runtime, node)
                self.assertEqual((state.status, state.appearance_status), ("preview", "preview"))
                self.assertIs(state.preview_ticket, active.ticket)
                self.assertIs(state.tone_histogram, result.tone_histogram)
                self.assertIs(state.appearance, result.appearance)
                read.assert_called_with(timeout=0)
            published = runtime.display_state(1, node, frame=self.FRAME, stage="TONE")
            self.assertIs(published.tone_histogram, old.tone_histogram)
            self.assertIs(published.appearance, old.appearance)
            self.assertIsNone(published.preview_ticket)
            with patch.object(self.policy, "preview_allowed", return_value=False):
                self.assertIs(self.draw_drag(runtime, node).appearance, old.appearance)
            for action in (collect, dispatch, deliver, route, runtime.on_display):
                action.assert_not_called()
        self.assertEqual(runtime.scope_states, states)
        self.assertIs(runtime.analysis_active, active)
        self.assertIs(runtime.scheduler, reservation)
        self.assertIs(scheduler._tasks[runtime._task_key(1)], task)
        self.assertFalse(active.cancel_event.is_set())
        self.assertEqual(len(executor.futures), 2)
        self.observe_appearance(runtime, node, dragging=False)
        self.assertIs(self.draw_drag(runtime, node).appearance, old.appearance)
        self.now += .02
        scheduler.advance()
        current = self.draw_drag(runtime, node)
        self.assertEqual((current.status, current.appearance_status), ("current", "current"))
        self.assertIsNone(current.preview_ticket)
        self.assertIs(current.tone_histogram, result.tone_histogram)
        self.assertIs(current.appearance, result.appearance)
        self.assertIsNone(runtime.analysis_active)
        capture.assert_not_called()

    def test_draw_requires_matching_editor_settings_source_and_appearance(self):
        scheduler, runtime, node, executor, _capture = self.pending_cached_tone(lambda: None)
        executor.complete()
        self.assertIsNotNone(self.draw_drag(runtime, node).preview_ticket)
        self.assertIsNone(self.draw_drag(runtime, node, key=2))
        self.assertIsNone(self.draw_drag(runtime, self.changed_id(2, "Grade")))
        self.assertIsNone(self.draw_drag(runtime, node, stage="LINEAR"))
        self.assertIsNone(self.draw_drag(runtime, node, frame=(91, 2, 0.)).preview_ticket)
        appearance = self.runtime._AppearanceKey(1)
        derived = runtime._scope_state(appearance)
        for change in (dict(capture_signature="other"), dict(analysis_signature="other"),
                       dict(source_generation=10), dict(desired_analysis_generation=10),
                       dict(published_analysis_generation=10), dict(failure_error="failed")):
            with self.subTest(change=change), patch.dict(runtime.scope_states, {
                    appearance: replace(derived, **change)}):
                self.assertIsNone(self.draw_drag(runtime, node).preview_ticket)
        active = runtime.analysis_active
        for change in (dict(source="direct"), dict(source_epoch=active.source_epoch + 1),
                       dict(ticket=replace(active.ticket, analysis_signature="other")),
                       dict(ticket=replace(active.ticket, source_signature="other")),
                       dict(ticket=replace(active.ticket, source_generation=42))):
            with self.subTest(change=change), patch.object(runtime, "analysis_active", replace(active, **change)):
                self.assertIsNone(self.draw_drag(runtime, node).preview_ticket)
        for key in (1, appearance):
            with patch.dict(runtime.revisions, {key: runtime._revision(key) + 1}):
                self.assertIsNone(self.draw_drag(runtime, node).preview_ticket)
        with patch.dict(runtime.source_epochs, {1: active.source_epoch + 1}):
            self.assertIsNone(self.draw_drag(runtime, node).preview_ticket)
        with patch.object(runtime, "working_space", return_value="ACEScg"):
            self.assertIsNone(self.draw_drag(runtime, node).preview_ticket)
        with patch.object(runtime, "output_settings", return_value=object()):
            self.assertIsNone(self.draw_drag(runtime, node).preview_ticket)
        with patch.object(runtime, "grade_settings", side_effect=ReferenceError("gone")):
            self.assertIsNone(self.draw_drag(runtime, node).preview_ticket)
        with patch.object(scheduler, "has", return_value=False):
            self.assertIsNone(self.draw_drag(runtime, node).preview_ticket)
        self.assertIsNotNone(self.draw_drag(runtime, node).preview_ticket)
        self._grade_settings = replace(self._grade_settings, tone=replace(
            self._grade_settings.tone, white_contrast=.2))
        self.assertIsNone(self.draw_drag(runtime, node).preview_ticket)
        runtime.tone_changed(node)
        self.observe_appearance(runtime, node, dragging=True)
        self.assertIsNone(self.draw_drag(runtime, node).preview_ticket)
        scheduler.advance()
        self.assertEqual(self.draw_drag(runtime, node).appearance_status, "retained")
        self.assertEqual(runtime.queued[1].ticket, runtime.demand(1))

    def test_draw_rejects_playback_recovery_retirement_and_cancellation(self):
        for change in ("playback", "recovery", "release", "cancel", "shutdown"):
            with self.subTest(change=change):
                scheduler, runtime, node, executor, _capture = self.pending_cached_tone(lambda: None)
                executor.complete()
                active = runtime.analysis_active
                {
                    "playback": lambda: runtime.playback_begin(self.FRAME[0]),
                    "recovery": lambda: scheduler.set_phase("recovering"),
                    "release": lambda: runtime.release(1),
                    "cancel": active.cancel_event.set,
                    "shutdown": runtime.begin_shutdown,
                }[change]()
                state = self.draw_drag(runtime, node)
                self.assertTrue(state is None or state.preview_ticket is None)
                self.assertFalse(runtime._input_analyses)

    def test_draw_leaves_failed_and_cancelled_jobs_to_scheduler(self):
        for failure in ("cancelled", "failed"):
            with self.subTest(failure=failure):
                scheduler, runtime, node, executor, _capture = self.pending_cached_tone(lambda: None)
                future = executor.futures[-1]
                if failure == "cancelled":
                    future.cancel()
                else:
                    future.set_exception(ValueError("broken analysis"))
                with patch.object(future, "result", side_effect=AssertionError("read failed job")):
                    self.assertIsNone(self.draw_drag(runtime, node).preview_ticket)
                self.assertIs(runtime.analysis_active.future, future)
                self.assertIsNone(runtime._scope_state(1).failure_error)
                scheduler.advance()
                self.assertIsNone(runtime.analysis_active)
                self.assertEqual(self.draw_drag(runtime, node).status, "error")

    def test_draw_requires_complete_active_stage_and_preserves_white_target_authority(self):
        for stage, field in (("LINEAR", "rgba"), ("WARP", "warp"), ("OUTPUT", "output"),
                             ("TONE", "tone_histogram")):
            with self.subTest(stage=stage):
                self.now = 0.
                scheduler = self.scheduler(clock=lambda: self.now)
                runtime, node, executor, _route, capture = self.pending_scope(scheduler=scheduler)
                runtime.observe_editor(1, None, node, frame=self.FRAME, stage=stage, dragging=True)
                runtime._remember_samples(runtime.demand(1).capture_signature, capture.return_value)
                scheduler.advance()
                value = executor.complete()
                active = runtime.analysis_active
                preview = self.draw_drag(runtime, node, stage)
                self.assertIs(preview.preview_ticket, active.ticket)
                self.assertEqual(preview.status, "preview")
                self.assertIsNotNone(getattr(preview, field))
                self.assertIsNone(runtime.begin_white_drag(1, node, frame=self.FRAME))
                if stage == "WARP":
                    self.assertEqual(len(preview.warp), 6)
                    incomplete = replace(value, warp=value.warp[:-1])
                else:
                    missing = {"LINEAR": "vectorscope", "OUTPUT": "output", "TONE": "appearance"}
                    incomplete = replace(value, **{missing[stage]: None})
                future = Future()
                future.set_result(replace(active.future.result(), value=incomplete))
                with patch.object(runtime, "analysis_active", replace(active, future=future)):
                    self.assertIsNone(self.draw_drag(runtime, node, stage).preview_ticket)
                self.now += .02
                scheduler.advance()
                current = self.draw_drag(runtime, node, stage)
                self.assertEqual(current.status, "current")
                self.assertIs(getattr(current, field), getattr(preview, field))
                capture.assert_not_called()

    def test_drag_refresh_restarts_after_preview_with_latest_observed_edit_only(self):
        scheduler, runtime, node, executor, capture = self.queued_cached_tone()
        preview = Mock(return_value=0.)
        scheduler.submit("grade", "consistency", preview, image_preview=True)
        first = runtime.demand(1)
        self.assertTrue(runtime.dispatch_cached_drag([first], lambda key: key == 1))
        self.assertIs(runtime.analysis_active.samples, capture.return_value)
        self.assertEqual(runtime.analysis_active.source, "cached")
        self.assertFalse(runtime.dispatch_cached_drag([first], lambda key: True))
        runtime.observe_work.assert_called_once()
        preview.assert_not_called()
        self.assertEqual(len(executor.futures), 1)

        runtime.tone_changed(node)
        self.observe_appearance(runtime, node, dragging=True,
                                tone=replace(self._grade_settings.tone, white_contrast=.2))
        retained = executor.complete()
        self.now += .02
        scheduler.advance()
        preview.assert_called_once()
        self.assertIsNone(runtime.analysis_active)
        runtime.tone_changed(node)
        trace, status, _ = self.observe_appearance(
            runtime, node, dragging=True, tone=replace(self._grade_settings.tone, white_contrast=.3),
        )
        self.assertEqual(status, "retained")
        self.assertIs(trace, retained.appearance)
        latest = runtime.demand(1)
        self.assertTrue(runtime.dispatch_cached_drag([latest], lambda key: True))
        self.assertEqual(runtime.analysis_active.ticket, latest)
        self.assertEqual(len(executor.futures), 2)
        current = executor.complete()
        self.observe_appearance(runtime, node, dragging=False)
        self.now += .02
        scheduler.advance()
        state = runtime.display_state(1, node, frame=self.FRAME, stage="TONE")
        self.assertEqual(preview.call_count, 2)
        self.assertEqual((state.status, state.appearance_status), ("current", "current"))
        self.assertIs(state.appearance, current.appearance)
        self.assertIs(state.tone_histogram, current.tone_histogram)
        self.assertFalse(scheduler.has(runtime._task_key(1)))
        capture.assert_not_called()

    def test_drag_refresh_rejects_replaced_demand_without_losing_queue_position(self):
        scheduler, runtime, node, executor, capture = self.queued_cached_tone()
        original = runtime.demand(1)
        entry = runtime.queued[1]

        def edit():
            runtime.tone_changed(node)
            self.observe_appearance(runtime, node, dragging=True,
                                    tone=replace(self._grade_settings.tone, white_contrast=.5))

        runtime.observe_work.side_effect = edit
        self.assertFalse(runtime.dispatch_cached_drag([original], lambda key: True))
        self.assertFalse(executor.futures)
        self.assertIs(runtime.queued[1], entry)
        self.assertNotEqual(entry.ticket, original)
        scheduler.advance()
        self.assertEqual(runtime.analysis_active.ticket, runtime.demand(1))
        capture.assert_not_called()

    def test_drag_refresh_cannot_capture_on_eviction_during_observation(self):
        scheduler, runtime, _node, executor, capture = self.queued_cached_tone()
        ticket = runtime.demand(1)

        def evict():
            for index in range(self.runtime.CACHE_LIMIT):
                runtime._remember_samples(str(index), capture.return_value)

        runtime.observe_work.side_effect = evict
        self.assertFalse(runtime.dispatch_cached_drag([ticket], lambda key: True))
        self.assertFalse(runtime.dispatch_cached_drag([ticket], lambda key: True))
        runtime.observe_work.assert_called_once()
        self.assertFalse(executor.futures)
        capture.assert_not_called()
        runtime.snapshot_scope.assert_not_called()
        self.assertEqual(scheduler.resources(runtime._task_key(1)), ("gpu",))
        scheduler.advance()
        capture.assert_called_once()
        self.assertEqual(runtime.analysis_active.source, "direct")

    def test_drag_refresh_rechecks_observation_and_live_drag_before_submission(self):
        for change in ("release", "stop", "playback", "revision", "frame", "close"):
            with self.subTest(change=change):
                _scheduler, runtime, node, executor, capture = self.queued_cached_tone()
                ticket = runtime.demand(1)
                runtime.observe_work.side_effect = {
                    "release": lambda: self.observe_appearance(runtime, node, dragging=False),
                    "stop": lambda: None,
                    "playback": lambda: runtime.playback_begin(self.FRAME[0]),
                    "revision": lambda: runtime.tone_changed(node),
                    "frame": lambda: runtime.frame_changed(self.FRAME[0]),
                    "close": lambda: runtime.release(1),
                }[change]
                self.assertFalse(runtime.dispatch_cached_drag([ticket], lambda key: change != "stop"))
                self.assertFalse(executor.futures)
                self.assertFalse(runtime.scheduler.busy)
                capture.assert_not_called()

    def test_drag_refresh_requires_scope_authority_and_supports_immediate_completion(self):
        scheduler, runtime, _node, executor, capture = self.queued_cached_tone()
        ticket = runtime.demand(1)
        decide = self.policy.step

        def withhold(state, event):
            if event.kind == "schedule_cached":
                return self.policy.Transition(state, self.policy.Effects())
            return decide(state, event)

        with patch.object(self.policy, "step", side_effect=withhold):
            self.assertFalse(runtime.dispatch_cached_drag([ticket], lambda key: True))
        self.assertFalse(executor.futures)
        self.assertEqual(runtime.queued[1].ticket, ticket)
        runtime.analysis_executor = ImmediateExecutor()
        self.assertTrue(runtime.dispatch_cached_drag([ticket], lambda key: True))
        self.assertTrue(runtime._scope_state(1).published_for_demand)
        self.assertFalse(scheduler.has_work())
        self.assertFalse(runtime.scheduler.busy)
        capture.assert_not_called()

    def test_failed_drag_submission_releases_worker_and_next_edit_recovers(self):
        scheduler, runtime, node, executor, capture = self.queued_cached_tone()
        with patch.object(executor, "submit", side_effect=RuntimeError("submission failed")):
            self.assertTrue(runtime.dispatch_cached_drag([runtime.demand(1)], lambda key: True))
        self.assertFalse(runtime.scheduler.busy)
        self.assertEqual(runtime._scope_state(1).failure_error, "submission failed")
        self.assertFalse(scheduler.has_work())
        runtime.tone_changed(node)
        self.observe_appearance(runtime, node, dragging=True,
                                tone=replace(self._grade_settings.tone, white_contrast=.2))
        self.assertTrue(runtime.dispatch_cached_drag([runtime.demand(1)], lambda key: True))
        executor.complete()
        self.now += .02
        scheduler.advance()
        self.assertTrue(runtime._scope_state(1).published_for_demand)
        self.assertIsNone(runtime._scope_state(1).failure_error)
        capture.assert_not_called()

    def test_output_retries_collect_the_drawn_plot_before_each_new_drag_request(self):
        self.now = 0.
        scheduler = self.scheduler(clock=lambda: self.now)
        output = self.kernel.OutputSettings(protection=.45)
        runtime, node, executor, _, capture = self.pending_scope(
            scheduler=scheduler, observe_work=Mock(), output_settings=lambda node: output,
        )
        self.observe_output(runtime, node)
        runtime._remember_samples(runtime.demand(1).capture_signature, capture.return_value)
        scheduler.advance()
        previous = executor.complete().output
        self.now += .03
        scheduler.advance()
        retry = Mock(side_effect=[.02, .02, .02, None])
        for i in range(5):
            output = replace(output, compression_reach=.05 * (i + 1))
            runtime.appearance_changed(node)
            if i == 1:
                scheduler.submit(("grade", "output"), "output_retry", retry)
            self.now += .03
            scheduler.advance()
            runtime.observe_editor(1, None, node, frame=self.FRAME, stage="OUTPUT", dragging=True)
            self.assertIsNone(runtime.analysis_active)
            self.assertTrue(runtime.dispatch_cached_drag([runtime.demand(1)], lambda key: True))
            retained = self.draw_drag(runtime, node, "OUTPUT")
            self.assertIs(retained.output, previous)
            self.assertEqual(retained.status, "updating")
            previous = executor.complete().output
            preview = self.draw_drag(runtime, node, "OUTPUT")
            self.assertIs(preview.output, previous)
            self.assertEqual(preview.status, "preview")
        self.now += .03
        scheduler.advance()
        self.assertEqual(retry.call_count, 4)
        self.assertEqual(self.observe_output(runtime, node).status, "current")
        self.assertFalse(scheduler.has_work())
        capture.assert_not_called()

    def test_preview_publishes_retained_tone_plots_then_dispatches_only_latest_edit(self):
        preview = Mock(return_value=0.)
        scheduler, runtime, node, executor, capture = self.pending_cached_tone(preview)
        for contrast in (.1, .2):
            runtime.tone_changed(node)
            self.observe_appearance(runtime, node, dragging=True,
                                    tone=replace(self._grade_settings.tone, white_contrast=contrast))
        self.assertFalse(runtime.queued)
        first = executor.complete()
        scheduler.advance()
        preview.assert_called_once()
        self.assertIsNone(runtime.analysis_active)
        retained = runtime.display_state(1, node, frame=self.FRAME, stage="TONE")
        self.assertEqual((retained.status, retained.appearance_status), ("updating", "retained"))
        self.assertIs(retained.appearance, first.appearance)
        self.assertIs(retained.tone_histogram, first.tone_histogram)
        self.assertEqual(len(executor.futures), 1)
        self.assertEqual(runtime.queued[1].ticket, runtime.demand(1))

        scheduler.advance()
        self.assertEqual(len(executor.futures), 2)
        self.assertEqual(runtime.analysis_active.ticket, runtime.demand(1))
        latest = executor.complete()
        self.now += .02
        self.observe_appearance(runtime, node, dragging=False)
        scheduler.advance()
        current = runtime.display_state(1, node, frame=self.FRAME, stage="TONE")
        self.assertEqual(preview.call_count, 2)
        self.assertEqual((current.status, current.appearance_status), ("current", "current"))
        self.assertIs(current.appearance, latest.appearance)
        self.assertIs(current.tone_histogram, latest.tone_histogram)
        self.assertFalse(scheduler.has(runtime._task_key(1)))
        capture.assert_not_called()

    def test_analysis_finishing_inside_preview_is_collected_for_its_editor(self):
        def preview():
            executor.complete()
            runtime.focus(2)

        scheduler, runtime, node, executor, capture = self.pending_cached_tone(preview)
        self.observe_appearance(runtime, node, key=2)
        scheduler.advance()
        self.assertTrue(runtime._scope_state(1).published_for_demand)
        self.assertFalse(runtime._scope_state(2).published_for_demand)
        self.assertIsNone(runtime.analysis_active)
        capture.assert_not_called()
        # The new editor has its own source epoch and needs its first read.
        scheduler.advance()
        self.assertEqual(runtime.analysis_active.ticket.key, 2)
        capture.assert_called_once()

    def test_playback_beginning_in_preview_keeps_the_original_poll_turn(self):
        def start_playback():
            runtime.playback_begin(self.FRAME[0])

        scheduler, runtime, _node, executor, capture = self.pending_cached_tone(start_playback)
        executor.complete()
        scheduler.advance()
        self.assertIn(1, runtime.playback_inputs)
        self.assertIsNotNone(runtime.analysis_active)
        self.assertFalse(runtime._input_analyses)
        scheduler.advance()
        self.assertIsNone(runtime.analysis_active)
        self.assertIn(1, runtime._input_analyses)
        capture.assert_not_called()

    def test_preview_never_polls_unfinished_analysis(self):
        scheduler, runtime, _node, executor, _capture = self.pending_cached_tone(lambda: None)
        with patch.object(runtime, "_poll_analysis_once", wraps=runtime._poll_analysis_once) as poll:
            scheduler.advance()
            poll.assert_not_called()
            self.assertIsNotNone(runtime.analysis_active)
            executor.complete()
            scheduler.advance()
            poll.assert_called_once()

    def test_preview_collection_requires_scope_policy_authority(self):
        scheduler, runtime, _node, executor, _capture = self.pending_cached_tone(lambda: None)
        executor.complete()
        decide = self.policy.scheduler_decision
        denied = []

        def withhold(scope, event):
            if event.kind == "collect_cached":
                denied.append(event)
                return self.policy.SchedulerDecision()
            return decide(scope, event)

        with patch.object(self.policy, "scheduler_decision", side_effect=withhold):
            scheduler.advance()
        self.assertEqual(len(denied), 1)
        self.assertIsNotNone(runtime.analysis_active)
        self.assertFalse(runtime._input_analyses)
        scheduler.advance()
        self.assertTrue(runtime._scope_state(1).published_for_demand)

    def test_invalidation_inside_preview_rejects_pixels_and_keeps_retry(self):
        def invalidate():
            runtime.frame_changed(self.FRAME[0])

        scheduler, runtime, _node, executor, capture = self.pending_cached_tone(invalidate)
        executor.complete()
        scheduler.advance()
        self.assertFalse(runtime._input_analyses)
        self.assertFalse(runtime.appearance_plots)
        self.assertIsNone(runtime.analysis_active)
        self.assertIn(1, runtime.queued)
        capture.assert_not_called()

    def test_obsolete_worker_failure_in_preview_preserves_latest_demand(self):
        scheduler, runtime, node, executor, capture = self.pending_cached_tone(lambda: None)
        runtime.tone_changed(node)
        self.observe_appearance(runtime, node, dragging=True,
                                tone=replace(self._grade_settings.tone, white_contrast=.2))
        executor.futures[0].set_exception(ValueError("obsolete analysis failed"))
        scheduler.advance()
        self.assertIsNone(runtime._scope_state(1).failure_error)
        self.assertEqual(runtime.queued[1].ticket, runtime.demand(1))
        self.assertFalse(runtime._input_analyses)
        scheduler.advance()
        self.assertEqual(runtime.analysis_active.ticket, runtime.demand(1))
        capture.assert_not_called()

    def test_release_inside_preview_cancels_and_leaves_retirement_to_normal_poll(self):
        def close():
            runtime.release(1)

        scheduler, runtime, _node, executor, capture = self.pending_cached_tone(close)
        scheduler.advance()
        self.assertTrue(executor.futures[0].cancelled())
        self.assertIsNotNone(runtime.analysis_active)
        scheduler.advance()
        self.assertIsNone(runtime.analysis_active)
        self.assertFalse(runtime._input_analyses)
        self.assertFalse(runtime.appearance_plots)
        self.assertFalse(scheduler.has_work())
        capture.assert_not_called()

    def test_direct_readback_analysis_keeps_ordinary_turn(self):
        now = [0.]
        scheduler = self.scheduler(clock=lambda: now[0])
        runtime, node, executor, _route, capture = self.pending_scope(scheduler=scheduler)
        self.observe_appearance(runtime, node)
        scheduler.advance()
        executor.complete()
        now[0] += .02
        scheduler.submit("grade", "consistency", lambda: None, image_preview=True)
        scheduler.advance()
        self.assertEqual(runtime.analysis_active.source, "direct")
        scheduler.advance()
        self.assertTrue(runtime._scope_state(1).published_for_demand)
        capture.assert_called_once()

    def test_white_drag_begins_only_with_the_current_linear_analysis(self):
        runtime, node, executor, _route, _capture = self.pending_scope()
        self.observe(runtime, node)
        self.assertTrue(runtime.poll())
        self.assertIsNone(runtime.begin_white_drag(1, node, frame=self.FRAME))
        result = executor.complete()
        self.assertFalse(runtime.poll())
        self.assertEqual(self.observe(runtime, node).status, "current")
        receipt, target, settings, output = runtime.begin_white_drag(1, node, frame=self.FRAME)
        self.assertIs(target, result.white_target)
        self.assertEqual(settings, self._grade_settings)
        self.assertEqual(output, self.kernel.OutputSettings())
        drag = self.white_drag.WhiteDrag.from_target(target, settings, output)
        self.assertIsNotNone(drag)
        moved = drag.move(settings.linear.source_xy, 10., 0., 300.)
        self.assertNotEqual(moved, settings.linear.source_xy)

        def current(stage="LINEAR", frame=self.FRAME):
            return runtime.white_drag_current(receipt, node, frame=frame, stage=stage)

        self.assertTrue(current())
        self.assertFalse(current("TONE"))
        self.assertFalse(current(frame=(91, 2, 0.)))
        self._grade_settings = replace(settings, linear=replace(settings.linear, source_xy=moved))
        self.assertTrue(current())
        self.assertIsNone(runtime.begin_white_drag(1, node, frame=self.FRAME))
        self._grade_settings = settings
        for output in (self.kernel.OutputSettings(compression_reach=.5, protection=.3),
                       self.kernel.OutputSettings(clip_negative=True)):
            with patch.object(runtime, "output_settings", return_value=output):
                self.assertFalse(current())
                self.assertIsNone(runtime.begin_white_drag(1, node, frame=self.FRAME))
        node.mute = True
        self.assertFalse(current())
        node.mute = False
        runtime.frame_changed(self.FRAME[0])
        self.assertFalse(current())
        self.assertIsNone(runtime.begin_white_drag(1, node, frame=self.FRAME))

    def test_reentrant_begin_and_edit_cannot_cancel_the_next_drag(self):
        with patch.dict(sys.modules, bpy=SimpleNamespace()):
            module = importlib.import_module(self.runtime.__package__ + ".interaction")
            callbacks = Mock()
            router = module.Interaction(None, callbacks, {}, None, None, None)
            router._control_values = Mock(return_value=(0.,))
            key = (1, 2)
            node = object()
            drag = module._Drag(key, (1, None), self.FRAME, "exposure", (), (), 1.,
                                "LINEAR", ("exposure",), (0.,))
            replacement = replace(drag, token=22)
            router.drags[1] = drag

            def reopen(*_args):
                router.drags[1] = replacement
                return 11

            callbacks.begin.side_effect = reopen
            self.assertFalse(router._edit_drag(drag, node, (1.,)))
            callbacks.cancel.assert_called_once_with(1, 11, True)
            callbacks.edit.assert_not_called()
            self.assertIs(router.drags[1], replacement)

            def displace(*_args):
                router.drags[1] = replacement
                return False

            callbacks.edit.side_effect = displace
            router.drags[1] = drag
            self.assertFalse(router._edit_drag(drag, node, (2.,)))
            callbacks.cancel.assert_called_once()
            self.assertIs(router.drags[1], replacement)

    def test_tab_switch_never_exposes_another_plot_as_linear_rgba(self):
        runtime, node, executor, _route, capture = self.pending_scope()
        for observe_stage in (self.observe_warp, self.observe_output):
            with self.subTest(stage=observe_stage.__name__):
                observe_stage(runtime, node)
                self.assertTrue(runtime.poll())
                executor.complete()
                self.assertFalse(runtime.poll())
                self.assertEqual(observe_stage(runtime, node).status, "current")
                pending = self.observe(runtime, node)
                self.assertEqual(pending.status, "updating")
                self.assertIsNone(pending.rgba)
                self.assertIsNone(pending.brightness)
                linear = executor.complete()
                self.assertFalse(runtime.poll())
                self.assertIs(self.observe(runtime, node).rgba, linear.vectorscope)
        capture.assert_called_once()

    def test_failed_superseded_analysis_reuses_input_for_latest_stage(self):
        runtime, node, executor, _route, capture = self.pending_scope()
        self.observe(runtime, node)
        self.assertTrue(runtime.poll())
        self.observe_appearance(runtime, node)
        latest = runtime.demand(1)
        self.assertNotIn(1, runtime.queued)
        executor.futures[0].set_exception(ValueError("Linear analysis failed"))
        self.assertTrue(runtime.poll())
        self.assertEqual(runtime.queued[1].ticket, latest)
        self.assertTrue(runtime.poll())
        self.assertEqual(runtime.analysis_active.ticket, latest)
        result = executor.complete()
        self.assertFalse(runtime.poll())
        state = runtime.display_state(1, node, frame=self.FRAME, stage="TONE")
        self.assertEqual((state.status, state.appearance_status), ("current", "current"))
        self.assertIs(state.appearance, result.appearance)
        capture.assert_called_once()

        self.observe_appearance(runtime, node, tone=self.kernel.ToneSettings(midtone_contrast=1))
        executor.futures[-1].set_exception(ValueError("Tone analysis failed"))
        self.assertFalse(runtime.poll())
        state = runtime.display_state(1, node, frame=self.FRAME, stage="TONE")
        self.assertEqual((state.status, state.appearance_status), ("error", "error"))
        self.assertEqual(state.appearance_error, "Tone analysis failed")
        self.assertIsNone(state.appearance)

    def test_pending_tone_result_satisfies_a_new_identical_revision(self):
        runtime, node, executor, _route, capture = self.pending_scope()
        self.observe_appearance(runtime, node)
        self.assertTrue(runtime.poll())
        runtime.tone_changed(node)
        self.observe_appearance(runtime, node)
        result = executor.complete()
        self.assertFalse(runtime.poll())
        state = runtime.display_state(1, node, frame=self.FRAME, stage="TONE")
        self.assertEqual((state.status, state.appearance_status), ("current", "current"))
        self.assertIs(state.tone_histogram, result.tone_histogram)
        self.assertIs(state.appearance, result.appearance)
        capture.assert_called_once()

    def test_return_to_published_settings_rejects_late_tone_analysis(self):
        runtime, node, executor, _route, capture = self.pending_scope()
        tone = self.kernel.ToneSettings()
        self.observe(runtime, node, tone=tone)
        self.assertTrue(runtime.poll())
        original = executor.complete()
        self.assertFalse(runtime.poll())
        self.observe(runtime, node, tone=replace(tone, midtone_contrast=1))
        restored = self.observe(runtime, node, tone=tone)
        self.assertEqual(restored.appearance_status, "current")
        self.assertIs(restored.appearance, original.appearance)
        executor.complete()
        self.assertFalse(runtime.poll())
        state = runtime.display_state(1, node, frame=self.FRAME, stage="TONE")
        self.assertEqual((state.status, state.appearance_status), ("current", "current"))
        self.assertIs(state.tone_histogram, original.tone_histogram)
        self.assertIs(state.appearance, original.appearance)
        capture.assert_called_once()

    def test_foreground_change_does_not_block_another_editors_worker(self):
        now = [0.]
        scheduler = self.scheduler(clock=lambda: now[0])
        runtime, node, executor, _route, capture = self.pending_scope(scheduler=scheduler)
        self.observe(runtime, node)
        scheduler.advance()
        self.observe(runtime, node, key=2)
        runtime.focus(2)
        executor.complete()
        now[0] += .02
        scheduler.advance()
        self.assertEqual(self.observe(runtime, node).status, "current")
        scheduler.advance()
        self.assertEqual(runtime.analysis_active.ticket.key, 2)
        executor.complete()
        now[0] += .02
        scheduler.advance()
        self.assertEqual(self.observe(runtime, node, key=2).status, "current")
        self.assertEqual(capture.call_count, 2)
        self.assertFalse(scheduler.has_work())

    def test_new_source_waits_for_gpu_after_previous_analysis_retires(self):
        now = [0.]
        scheduler = self.scheduler(clock=lambda: now[0])
        ready = Mock(return_value=True)
        runtime, node, executor, route, capture = self.pending_scope(
            scheduler=scheduler, resource_ready=ready,
        )
        self.observe(runtime, node)
        scheduler.advance()
        ready.return_value = False
        route["capture_signature"] = "new frame"
        self.observe(runtime, node)
        executor.complete()
        now[0] += .02
        scheduler.advance()
        self.assertIsNone(runtime.analysis_active)
        self.assertIsNone(self.observe(runtime, node).rgba)
        now[0] += .02
        scheduler.advance()
        key = runtime._task_key(1)
        self.assertEqual(scheduler.resources(key), ("gpu",))
        scheduler.advance()
        capture.assert_called_once()
        ready.return_value = True
        now[0] += .02
        scheduler.advance()
        self.assertEqual(capture.call_count, 2)
        executor.complete()
        now[0] += .02
        scheduler.advance()
        self.assertEqual(self.observe(runtime, node).status, "current")

    def test_cpu_analysis_publishes_without_waiting_for_gpu_readiness(self):
        pixels = np.ones((4, 4, 4), dtype=np.float32)
        now = [0.0]
        scheduler = self.scheduler(clock=lambda: now[0])
        resource_ready = Mock(return_value=True)
        executor = PendingExecutor()
        runtime = self.make_runtime(
            Mock(),
            lambda: 'Linear Rec.709',
            create_job=Mock(),
            scheduler=scheduler,
            resource_ready=resource_ready,
            analysis_executor=executor,
        )
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree)
        route = {"owner_kind": "compositor", "capture_signature": "frame",
                 "source_signature": "source"}
        with (patch.object(self.runtime.routes, "describe_vectorscope", return_value=route),
              patch.object(self.runtime, "capture_loaded_image", return_value=pixels)):
            self.observe(runtime, node)
            scheduler.advance()
            self.assertIsNotNone(runtime.analysis_active)
            self.assertEqual(scheduler._tasks[runtime._task_key(1)].resources, ())

            executor.complete()
            resource_ready.return_value = False
            now[0] += 0.02
            scheduler.advance()

        self.assertEqual(resource_ready.call_count, 1)
        self.assertIsNone(runtime.analysis_active)
        self.assertTrue(runtime._scope_state(1).published_for_demand)
        self.assertIsNotNone(runtime.demand(1))

    def test_helper_handoff_keeps_polling_analysis_after_releasing_gpu(self):
        now = [0.]
        scheduler = self.scheduler(clock=lambda: now[0])
        runtime, node, executor, _route, capture = self.pending_scope(scheduler=scheduler)
        runtime.snapshot_scope.return_value = (None, "snapshot.blend", [])
        runtime.create_job.return_value.advance.return_value = {"rgba": capture.return_value}
        capture.return_value = None
        key = runtime._task_key(1)
        self.observe_appearance(runtime, node)
        scheduler.advance()
        self.assertIsNotNone(runtime.active)
        self.assertEqual(scheduler.resources(key), ("gpu",))
        now[0] += .02
        scheduler.advance()
        self.assertIsNone(runtime.active)
        self.assertTrue(scheduler.has(key))
        self.assertEqual(scheduler.resources(key), ())
        result = executor.complete()
        now[0] += .02
        scheduler.advance()
        self.assertFalse(scheduler.has(key))
        state = runtime.display_state(1, node, frame=self.FRAME, stage="TONE")
        self.assertEqual((state.status, state.appearance_status), ("current", "current"))
        self.assertIs(state.appearance, result.appearance)

    def test_playback_readiness_failure_isolated_between_cached_and_queued_editors(self):
        now = [0.]
        scheduler = self.scheduler(clock=lambda: now[0])

        def ready(grades):
            if grades == ("broken",):
                raise RuntimeError("unreadable upstream Grade")
            return True

        runtime, node, executor, _route, capture = self.pending_scope(
            scheduler=scheduler, upstream_ready=ready,
        )
        scene = self.FRAME[0]
        appearance = self.runtime._AppearanceKey
        self.observe_appearance(runtime, node, key=1)
        scheduler.advance()
        executor.complete()
        now[0] += .1
        scheduler.advance()
        self.observe_appearance(runtime, node, key=2)
        runtime._plot_grades[2] = ("broken",)
        self.observe_appearance(runtime, node, key=3)
        self.assertEqual(runtime.playback_begin(scene), (1, 2, 3))
        self.assertIn(scene, runtime.playing_scenes)
        self.assertEqual(set(runtime.playback_inputs), {1, 3})
        self.assertEqual(capture.call_count, 2)
        self.assertIsNone(runtime.demand(2))
        self.assertIsNone(runtime.demand(appearance(2)))
        failed = runtime.display_state(2, node, frame=self.FRAME, stage="TONE")
        self.assertEqual((failed.status, failed.appearance_status), ("error", "error"))
        self.assertEqual(failed.error, "unreadable upstream Grade")

        pinned = runtime.playback_inputs[1]
        self.assertEqual(runtime.playback_begin(scene), ())
        self.assertIs(runtime.playback_inputs[1], pinned)
        executor.complete()
        now[0] += .1
        scheduler.advance()
        self.observe_appearance(runtime, node, key=2)
        self.observe_appearance(runtime, node, key=4)
        scheduler.advance()
        self.assertEqual(capture.call_count, 2)
        self.assertEqual(runtime.playback_end(scene), (1, 2, 3, 4))
        self.assertFalse(runtime.playback_inputs)
        self.assert_no_demands(runtime)
        self.observe_appearance(runtime, node, key=2)
        ticket = runtime.demand(2)
        original = runtime._scope_state(2)
        self.assertEqual(runtime.playback_end(scene), ())
        self.assertIs(runtime._scope_state(2), original)
        self.assertEqual(runtime.demand(2), ticket)
        self.assertIsNotNone(runtime.demand(appearance(2)))
        now[0] += .1
        scheduler.advance()
        self.assertEqual(capture.call_count, 3)

    def test_playback_helper_failure_withdraws_both_tone_demands(self):
        now = [0.]
        scheduler = self.scheduler(clock=lambda: now[0])
        runtime, node, _executor, _route, capture = self.pending_scope(scheduler=scheduler)
        runtime.snapshot_scope.return_value = (None, "snapshot.blend", [])
        capture.return_value = None
        runtime.create_job.return_value.advance.side_effect = RuntimeError("capture failed")
        self.observe_appearance(runtime, node)
        runtime.playback_begin(self.FRAME[0])
        self.assertIn(1, runtime.playback_inputs)
        now[0] += .1
        scheduler.advance()
        self.assertFalse(runtime.playback_inputs)
        self.assert_no_demands(runtime)
        failed = runtime.display_state(1, node, frame=self.FRAME, stage="TONE")
        self.assertEqual((failed.status, failed.appearance_status), ("error", "error"))
        self.assertEqual(failed.appearance_error, "capture failed")
        self.assertFalse(scheduler.has_work())

    def test_playback_helper_failure_after_edit_does_not_orphan_empty_pin(self):
        now = [0.]
        scheduler = self.scheduler(clock=lambda: now[0])
        runtime, node, _executor, _route, capture = self.pending_scope(scheduler=scheduler)
        runtime.snapshot_scope.return_value = (None, "snapshot.blend", [])
        capture.return_value = None
        runtime.create_job.return_value.advance.side_effect = RuntimeError("outdated failure")
        self.observe_appearance(runtime, node)
        runtime.playback_begin(self.FRAME[0])
        runtime.tone_changed(node)
        now[0] += .1
        scheduler.advance()
        self.assertFalse(runtime.playback_inputs)
        self.assert_no_demands(runtime)
        display = runtime.display_state(1, node, frame=self.FRAME, stage="TONE")
        self.assertEqual((display.status, display.appearance_status), ("updating", "updating"))
        self.assertIsNone(display.error)
        self.assertFalse(scheduler.has_work())

    def test_playback_previous_frame_pin_survives_a_turn_before_reobservation(self):
        now = [0.]
        scheduler = self.scheduler(clock=lambda: now[0])
        runtime, node, executor, route, capture = self.pending_scope(scheduler=scheduler)
        scene = self.FRAME[0]
        self.observe_appearance(runtime, node)
        scheduler.advance()
        executor.complete()
        now[0] += .1
        scheduler.advance()
        previous = runtime.demand(1).capture_signature
        route["capture_signature"] = "queued frame"
        self.observe_appearance(runtime, node)
        self.assertIn(1, runtime.queued)
        runtime.playback_begin(scene)
        self.assertFalse(runtime.queued)
        self.assert_no_demands(runtime)
        scheduler.advance()
        self.assertEqual(runtime.playback_inputs[1].signature, previous)
        self.observe_appearance(runtime, node)
        self.assertEqual(runtime.demand(1).capture_signature, previous)
        scheduler.advance()
        executor.complete()
        now[0] += .1
        scheduler.advance()
        display = runtime.display_state(1, node, frame=self.FRAME, stage="TONE")
        self.assertEqual((display.status, display.appearance_status), ("updating", "updating"))
        self.assertIsNotNone(display.appearance)
        self.assertEqual(capture.call_count, 1)
        route["source_signature"] = "incompatible"
        self.observe_appearance(runtime, node)
        self.assert_no_demands(runtime)
        self.assertFalse(runtime.playback_inputs)

    def test_playback_dispatch_exception_releases_editor_and_ends_the_offer(self):
        scheduler = self.scheduler()
        runtime, node, _executor, _route, capture = self.pending_scope(scheduler=scheduler)
        scene = self.FRAME[0]
        self.observe_appearance(runtime, node)
        with patch.object(scheduler, "dispatch_playback_capture",
                          side_effect=RuntimeError("scheduler rejected admission")):
            runtime.playback_begin(scene)
        self.assertIn(scene, runtime.playing_scenes)
        self.assertIsNone(runtime._playback_offer)
        self.assert_no_demands(runtime)
        self.assertFalse(runtime.playback_inputs)
        self.assertFalse(scheduler.has_work())
        failed = runtime.display_state(1, node, frame=self.FRAME, stage="TONE")
        self.assertEqual(failed.appearance_error, "scheduler rejected admission")
        capture.assert_not_called()

    def test_stopped_analysis_cannot_repin_on_immediate_restart(self):
        now = [0.]
        scheduler = self.scheduler(clock=lambda: now[0])
        runtime, node, executor, _route, capture = self.pending_scope(scheduler=scheduler)
        scene = self.FRAME[0]
        self.observe_appearance(runtime, node)
        runtime.playback_begin(scene)
        self.assertIn(1, runtime.playback_inputs)
        self.assertTrue(executor.futures[0].set_running_or_notify_cancel())
        result = executor.calls[0]()
        runtime.playback_end(scene)
        self.observe_appearance(runtime, node)
        runtime.playback_begin(scene)
        self.assertFalse(runtime.playback_inputs)
        self.assert_no_demands(runtime)
        executor.futures[0].set_result(result)
        now[0] += .1
        scheduler.advance()
        self.assertFalse(runtime._input_analyses)
        self.assertFalse(runtime.appearance_plots)
        self.assertFalse(runtime.samples)
        self.assertFalse(runtime.playback_inputs)
        self.assertFalse(runtime.scheduler.busy)
        self.assertEqual(capture.call_count, 1)

    def test_playback_admission_and_scene_callbacks_require_policy_authority(self):
        scheduler = self.scheduler()
        runtime, node, _executor, _route, capture = self.pending_scope(scheduler=scheduler)
        scene = self.FRAME[0]
        self.observe_appearance(runtime, node)
        with patch.object(self.policy, "playback_boundary", return_value=None):
            self.assertEqual(runtime.playback_begin(scene), ())
        self.assertNotIn(scene, runtime.playing_scenes)
        with patch.object(self.policy, "playback_admission",
                          return_value=self.policy.PlaybackDecision()):
            runtime.playback_begin(scene)
        self.assertFalse(runtime.playback_inputs)
        self.assertIsNotNone(runtime.demand(1))
        self.assertIsNotNone(runtime.demand(self.runtime._AppearanceKey(1)))
        scheduler.advance()
        capture.assert_not_called()
        self.assert_no_demands(runtime)
        self.assertFalse(scheduler.has_work())

    def test_playback_reanalyzes_frozen_pixels_and_recaptures_the_stopped_frame(self):
        pixels = np.array([[[.12, .06, .02, 1.], [.9, .7, .3, 1.]]], dtype=np.float32)
        node = self.changed_id(1, "Grade", id_data=self.changed_id(100, "CompositorNodeTree"))
        now = [0.]
        scheduler = self.scheduler(clock=lambda: now[0])
        runtime = self.make_runtime(
            Mock(),
            lambda: 'Linear Rec.709',
            create_job=Mock(),
            scheduler=scheduler,
            analysis_executor=ImmediateExecutor(),
        )
        route = {"owner_kind": "compositor", "capture_signature": "initial", "source_signature": "source"}
        with (patch.object(self.runtime.routes, "describe_vectorscope", return_value=route),
              patch.object(self.runtime, "capture_loaded_image", return_value=pixels) as capture):
            initial = self.kernel.ToneSettings()
            self.observe(runtime, node, tone=initial)
            scheduler.advance()
            baseline = self.observe(runtime, node, tone=initial)
            self.assertEqual(baseline.appearance_status, "current")
            runtime.playback_begin(self.FRAME[0])
            for frame_number, exposure in ((2, 2.), (3, -2.)):
                frame = self.FRAME[0], frame_number, 0.
                route["capture_signature"] = str(frame_number)
                self._grade_settings = replace(self._grade_settings, linear=self.kernel.LinearSettings(exposure=exposure))
                runtime.frame_changed(frame[0])
                self.observe(runtime, node, frame=frame, tone=initial)
                now[0] += .1
                scheduler.advance()
                updated = self.observe(runtime, node, frame=frame, tone=initial)
                self.assertEqual((updated.status, updated.appearance_status), ("updating", "updating"))
                self.assertFalse(np.array_equal(baseline.tone_histogram, updated.tone_histogram))
                self.assertIsNotNone(updated.appearance)
                self.assertEqual(capture.call_count, 1)
            runtime.playback_end(frame[0])
            self.observe(runtime, node, frame=frame, tone=initial)
            now[0] += .1
            scheduler.advance()
            stopped = self.observe(runtime, node, frame=frame, tone=initial)
            self.assertEqual((stopped.status, stopped.appearance_status), ("current", "current"))
            self.assertEqual(capture.call_count, 2)

    def test_playback_opens_no_capture_after_the_first_frame(self):
        tree = self.changed_id(100, "ShaderNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree)
        create_job = Mock()
        scheduler = self.scheduler()
        snapshot = Mock(return_value=(None, "snapshot.blend", []))
        runtime = self.make_runtime(
            snapshot,
            lambda: 'Linear Rec.709',
            create_job=create_job,
            scheduler=scheduler,
            analysis_executor=ImmediateExecutor(),
        )
        route = {"owner_kind": "material", "capture_signature": "frame", "source_signature": "source"}
        with (patch.object(self.runtime.routes, "describe_vectorscope", return_value=route),
              patch.object(self.runtime, "capture_loaded_image", return_value=None)):
            self.observe(runtime, node)
            scheduler.submit("render", "render", lambda: None)
            runtime.playback_begin(self.FRAME[0])
            scheduler.advance()
            for key in (1, 2):
                display = self.observe(runtime, node, key=key)
                scheduler.advance()
                self.assertEqual(display.status, "updating")
                self.assertIsNone(display.rgba)
            snapshot.assert_not_called()
            create_job.assert_not_called()
            runtime.playback_end(self.FRAME[0])
            self.observe(runtime, node)
            scheduler.advance()
            create_job.assert_called_once()

    def test_preempted_playback_capture_without_pixels_releases_both_tone_demands(self):
        scheduler = self.scheduler()
        runtime, node, _executor, _route, capture = self.pending_scope(scheduler=scheduler)
        runtime.snapshot_scope.return_value = (None, "snapshot.blend", [])
        capture.return_value = None
        job = runtime.create_job.return_value
        job.retired.return_value = True
        self.observe_appearance(runtime, node)
        runtime.playback_begin(self.FRAME[0])
        self.assertIsNone(runtime.playback_inputs[1].samples)
        self.assertIsNotNone(runtime.demand(self.runtime._AppearanceKey(1)))
        scheduler.submit("render", "render", lambda: None)
        scheduler.advance()
        job.cancel.assert_called_once_with()
        scheduler.advance()
        self.assertFalse(runtime.scheduler.busy)
        self.assertFalse(runtime.playback_inputs)
        self.assert_no_demands(runtime)
        self.assertFalse(runtime.queued)
        self.assertFalse(scheduler.has_work())
        self.observe_appearance(runtime, node)
        scheduler.advance()
        runtime.create_job.assert_called_once()
        self.assertFalse(scheduler.has_work())
        runtime.playback_end(self.FRAME[0])
        self.observe_appearance(runtime, node)
        scheduler.advance()
        self.assertEqual(runtime.create_job.call_count, 2)

    def test_preempted_capture_outside_playback_resumes_after_retirement(self):
        scheduler = self.scheduler()
        runtime, node, _executor, _route, capture = self.pending_scope(scheduler=scheduler)
        runtime.snapshot_scope.return_value = (None, "snapshot.blend", [])
        capture.return_value = None
        runtime.create_job.return_value.retired.return_value = True
        self.observe(runtime, node)
        scheduler.advance()
        ticket = runtime.active.ticket
        scheduler.submit("render", "render", lambda: None)
        scheduler.advance()
        scheduler.advance()
        self.assertEqual(runtime.queued[1].ticket, ticket)
        scheduler.advance()
        self.assertEqual(runtime.active.ticket, ticket)
        self.assertEqual(runtime.create_job.call_count, 2)

    def test_throwing_cancel_and_retirement_probe_keep_the_lifecycle_turn(self):
        now = [0.]
        scheduler = self.scheduler(clock=lambda: now[0])
        runtime, node, _executor, _route, capture = self.pending_scope(scheduler=scheduler)
        capture.return_value = None
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "old"
        root.mkdir()
        runtime.snapshot_scope.side_effect = [(root, "old.blend", []), (None, "new.blend", [])]
        job = runtime.create_job.return_value
        job.cancel.side_effect = [RuntimeError("cancel failed"), None]
        job.retired.side_effect = [RuntimeError("probe failed"), False, True]
        self.observe(runtime, node)
        scheduler.advance()
        first = runtime.active
        scheduler.submit("render", "render", lambda: None)
        scheduler.advance()
        retirement = runtime._retirement_task_key()
        self.assertTrue(scheduler.has(retirement))
        for _ in range(2):
            now[0] += .1
            scheduler.advance()
            self.assertTrue(scheduler.has(retirement))
            self.assertIs(runtime.active, first)
            self.assertTrue(root.is_dir())
            self.assertTrue(runtime.scheduler.busy)
            self.assertEqual(runtime.create_job.call_count, 1)
        self.assertEqual(job.cancel.call_count, 2)
        job.advance.assert_not_called()
        now[0] += .1
        scheduler.advance()
        self.assertFalse(scheduler.has(retirement))
        self.assertFalse(root.exists())
        self.assertFalse(runtime.scheduler.busy)
        scheduler.advance()
        replacement = runtime.active
        self.assertEqual(replacement.ticket, first.ticket)
        self.assertIsNot(replacement.owner, first.owner)
        self.assertIsNone(runtime._retire_paused_capture(first))
        self.assertIs(runtime.active, replacement)
        self.assertEqual(job.retired.call_count, 3)

    def test_throwing_advance_holds_snapshot_until_retired_and_fails_once(self):
        runtime, node, executor, _route, capture = self.pending_scope()
        capture.return_value = None
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "capture"
        root.mkdir()
        runtime.snapshot_scope.return_value = (root, "snapshot.blend", [])
        job = runtime.create_job.return_value
        job.advance.side_effect = RuntimeError("capture poll failed")
        job.retired.side_effect = [False, RuntimeError("retirement unknown"), True]
        self.observe(runtime, node)
        self.assertTrue(runtime.poll())
        first = runtime.active
        for _ in range(2):
            self.assertTrue(runtime.poll())
            self.assertIs(runtime.active, first)
            self.assertTrue(runtime.scheduler.busy)
            self.assertTrue(root.is_dir())
            self.assertFalse(runtime._input_analyses)
            self.assertFalse(runtime.appearance_plots)
        self.assertFalse(runtime.poll())
        self.assertFalse(runtime.scheduler.busy)
        self.assertIsNone(runtime.active)
        self.assertFalse(root.exists())
        self.assertFalse(executor.calls)
        self.assertEqual(runtime._scope_state(1).failure_error, "capture poll failed")
        job.advance.assert_called_once_with()
        job.cancel.assert_called_once_with()

    def test_retirement_registration_failure_leaves_owner_turn_available(self):
        now = [0.]
        scheduler = self.scheduler(clock=lambda: now[0])
        runtime, node, _executor, _route, capture = self.pending_scope(scheduler=scheduler)
        capture.return_value = None
        runtime.snapshot_scope.return_value = (None, "snapshot.blend", [])
        self.observe(runtime, node)
        scheduler.advance()
        first = runtime.active
        scheduler.submit("render", "render", lambda: None)
        with patch.object(scheduler, "submit", side_effect=RuntimeError("submit failed")):
            scheduler.advance()
        first.job.cancel.assert_called_once_with()
        self.assertFalse(scheduler.has(runtime._retirement_task_key()))
        self.assertTrue(runtime._task_ready(1))
        self.assertFalse(runtime._task_ready(2))
        now[0] += .2
        scheduler.advance()
        self.assertIsNone(runtime.active)
        self.assertFalse(runtime.scheduler.busy)
        self.assertEqual(runtime.queued[1].ticket, first.ticket)
        first.job.advance.assert_not_called()

    def test_retirement_registration_retried_after_editor_closes(self):
        scheduler = self.scheduler()
        runtime, node, _executor, _route, capture = self.pending_scope(scheduler=scheduler)
        capture.return_value = None
        runtime.snapshot_scope.return_value = (None, "snapshot.blend", [])
        self.observe(runtime, node)
        scheduler.advance()
        first = runtime.active
        retirement = runtime._retirement_task_key()
        with patch.object(scheduler, "submit", side_effect=RuntimeError("submit failed")):
            runtime.release(1)
            self.assertTrue(runtime.poll())
        self.assertFalse(runtime.editors)
        self.assertFalse(scheduler.has(retirement))
        self.assertEqual(scheduler.resources(runtime._task_key(1)), ("gpu",))
        first.job.cancel.assert_called_once_with()
        self.assertTrue(runtime.poll())
        self.assertTrue(scheduler.has(retirement))
        scheduler.advance()
        self.assertIsNone(runtime.active)
        self.assertFalse(runtime.scheduler.busy)
        self.assertFalse(runtime.queued)
        first.job.advance.assert_not_called()

    def test_withheld_release_keeps_scope_snapshot_and_blocks_analysis(self):
        runtime, node, executor, _route, capture = self.pending_scope()
        runtime.create_job.return_value.advance.return_value = {"rgba": capture.return_value}
        capture.return_value = None
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "capture"
        root.mkdir()
        runtime.snapshot_scope.return_value = (root, "snapshot.blend", [])
        self.observe(runtime, node)
        self.assertTrue(runtime.poll())
        first = runtime.active
        step = self.ownership.step

        def deny_release(state, event):
            after, effects = step(state, event)
            return (after, self.ownership.Effects()) if effects.action == "release" else (after, effects)

        with patch.object(self.ownership, "step", side_effect=deny_release):
            self.assertTrue(runtime.poll())
        self.assertIs(runtime.active, first)
        self.assertTrue(runtime.scheduler.busy)
        self.assertTrue(root.is_dir())
        self.assertFalse(executor.calls)
        self.assertFalse(runtime._input_analyses)
        self.assertFalse(runtime.appearance_plots)

    def test_playback_release_requires_policy_effect(self):
        scheduler = self.scheduler()
        runtime, node, _executor, _route, capture = self.pending_scope(scheduler=scheduler)
        runtime.snapshot_scope.return_value = (None, "snapshot.blend", [])
        capture.return_value = None
        runtime.create_job.return_value.retired.return_value = True
        self.observe_appearance(runtime, node)
        runtime.playback_begin(self.FRAME[0])
        scheduler.submit("render", "render", lambda: None)
        scheduler.advance()
        step = self.policy.step
        denied = []

        def deny_release(state, event):
            result = step(state, event)
            if result.effects.release_playback:
                denied.append(event.kind)
                return replace(result, effects=replace(result.effects, release_playback=False))
            return result

        with patch.object(self.policy, "step", side_effect=deny_release):
            scheduler.advance()
        self.assertEqual(denied, ["deferred"])
        self.assertIn(1, runtime.playback_inputs)
        self.assertIsNotNone(runtime.demand(1))
        self.assertIsNotNone(runtime.demand(self.runtime._AppearanceKey(1)))

    def test_queued_shader_capture_can_finish_in_playback_and_is_pinned(self):
        node = self.changed_id(1, "Grade", id_data=self.changed_id(100, "ShaderNodeTree"))
        now = [0.]
        scheduler = self.scheduler(clock=lambda: now[0])
        pixels = np.full((2, 2, 4), (.2, .4, .3, 1.), dtype=np.float32)
        job = Mock()
        job.retired.return_value = True
        job.advance.return_value = {"rgba": pixels}
        create_job = Mock(return_value=job)
        runtime = self.make_runtime(
            Mock(return_value=(None, 'snapshot.blend', [])),
            lambda: 'Linear Rec.709',
            create_job=create_job,
            scheduler=scheduler,
            analysis_executor=ImmediateExecutor(),
        )
        route = {"owner_kind": "material", "capture_signature": "frame 1", "source_signature": "source"}
        with (patch.object(self.runtime.routes, "describe_vectorscope", return_value=route),
              patch.object(self.runtime, "capture_loaded_image", return_value=None)):
            self.observe(runtime, node)
            runtime.playback_begin(self.FRAME[0])
            create_job.assert_called_once()
            self.assertIs(runtime.active.job, job)
            route["capture_signature"] = "frame 2"
            frame = self.FRAME[0], 2, 0.
            runtime.frame_changed(frame[0])
            self.observe(runtime, node, frame=frame)
            now[0] += .1
            scheduler.advance()
            display = self.observe(runtime, node, frame=frame)
            self.assertEqual(display.status, "updating")
            self.assertIsNotNone(display.rgba)
            job.cancel.assert_not_called()
            for index in range(self.runtime.CACHE_LIMIT):
                runtime._remember_samples(str(index), pixels)
            self._grade_settings = replace(self._grade_settings, linear=self.kernel.LinearSettings(exposure=1.))
            self.observe(runtime, node, frame=frame)
            now[0] += .1
            scheduler.advance()
            self.assertIsNot(self.observe(runtime, node, frame=frame).rgba, display.rgba)
            create_job.assert_called_once()
            route["source_signature"] = "reconnected input"
            blank = self.observe(runtime, node, frame=frame)
            self.assertEqual(blank.status, "updating")
            self.assertIsNone(blank.rgba)
            self.assertNotIn(1, runtime.playback_inputs)
            runtime.playback_end(frame[0])
            self.observe(runtime, node, frame=frame)
            now[0] += .1
            scheduler.advance()
            self.assertEqual(create_job.call_count, 2)

    def test_continuous_tone_edits_publish_lagging_analysis_and_queue_latest(self):
        pixels = np.ones((4, 4, 4), dtype=np.float32)
        now = [0.0]
        scheduler = self.scheduler(clock=lambda: now[0])
        executor = PendingExecutor()
        runtime = self.make_runtime(
            Mock(),
            lambda: 'Linear Rec.709',
            create_job=Mock(),
            scheduler=scheduler,
            analysis_executor=executor,
        )
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree)
        route = {"owner_kind": "compositor", "capture_signature": "frame",
                 "source_signature": "source"}
        first_tone = self.kernel.ToneSettings(midtone_contrast=0)
        intermediate_tone = self.kernel.ToneSettings(midtone_contrast=1)
        latest_tone = self.kernel.ToneSettings(midtone_contrast=2)
        key = runtime._task_key(1)
        with (patch.object(self.runtime.routes, "describe_vectorscope", return_value=route),
              patch.object(self.runtime, "capture_loaded_image", return_value=pixels)):
            self.observe(runtime, node, tone=first_tone)
            scheduler.advance()
            self.assertIsNotNone(runtime.analysis_active)
            self.assertIn(1, runtime.queued)

            self.assertEqual(runtime.tone_changed(node), (1,))
            self.observe(runtime, node, tone=intermediate_tone)
            # The next slider edit is reported before the scope timer observes it.
            self.assertEqual(runtime.tone_changed(node), (1,))

            self.assertNotIn(1, runtime.queued)
            self.assertTrue(scheduler.has(key))
            first_result = executor.complete()
            now[0] += 0.02
            scheduler.advance()

            retained = runtime.display_state(
                1, node, frame=self.FRAME, stage="TONE",
            )
            self.assertEqual(retained.status, "updating")
            self.assertIs(retained.tone_histogram, first_result.tone_histogram)
            self.assertEqual(retained.appearance_status, "retained")
            self.assertIs(retained.appearance, first_result.appearance)

            self.assertEqual(runtime.tone_changed(node), (1,))
            self.observe(runtime, node, tone=latest_tone)
            self.assertEqual(tuple(runtime.queued), (1,))
            queued_ticket = runtime.queued[1].ticket
            self.assertEqual(queued_ticket.generation, runtime.demand(1).generation)
            self.assertEqual(queued_ticket.analysis_signature,
                             runtime.demand(1).analysis_signature)

            scheduler.advance()

        self.assertEqual(len(executor.futures), 2)
        self.assertIsNotNone(runtime.analysis_active)
        self.assertEqual(runtime.analysis_active.ticket.analysis_signature,
                         runtime.demand(1).analysis_signature)
        self.assertTrue(scheduler.has(key))

        latest_payload = runtime.payloads[1]
        self.assertEqual(latest_payload.settings.tone, latest_tone)
        latest_result = executor.complete()
        now[0] += 0.02
        scheduler.advance()
        with patch.object(self.runtime.routes, "describe_vectorscope", return_value=route):
            current = self.observe(runtime, node, tone=latest_tone)
        self.assertEqual(current.status, "current")
        self.assertIs(current.tone_histogram, latest_result.tone_histogram)
        self.assertEqual(current.appearance_status, "current")
        self.assertIs(current.appearance, latest_result.appearance)
        runtime.finish_shutdown()

    def test_poll_restores_scheduler_task_for_in_flight_analysis(self):
        pixels = np.ones((4, 4, 4), dtype=np.float32)
        scheduler = self.scheduler()
        executor = PendingExecutor()
        runtime = self.make_runtime(
            Mock(),
            lambda: 'Linear Rec.709',
            create_job=Mock(),
            scheduler=scheduler,
            analysis_executor=executor,
        )
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree)
        route = {"owner_kind": "compositor", "capture_signature": "frame",
                 "source_signature": "source"}
        key = runtime._task_key(1)
        with (patch.object(self.runtime.routes, "describe_vectorscope", return_value=route),
              patch.object(self.runtime, "capture_loaded_image", return_value=pixels)):
            self.observe(runtime, node)
            scheduler.advance()
            self.assertIsNotNone(runtime.analysis_active)

            scheduler.discard_ordinary()
            self.assertFalse(scheduler.has(key))
            executor.complete()

            self.assertTrue(runtime.poll())
            self.assertTrue(scheduler.has(key))
            self.assertEqual(scheduler._tasks[key].resources, ())
            scheduler.advance()

        self.assertIsNone(runtime.analysis_active)
        self.assertTrue(runtime._scope_state(1).published_for_demand)
        self.assertIsNotNone(runtime.demand(1))
        runtime.finish_shutdown()

    def test_lifecycle_recovery_retires_stale_analysis_without_publication(self):
        pixels = np.ones((4, 4, 4), dtype=np.float32)
        now = [0.0]
        scheduler = self.scheduler(clock=lambda: now[0])
        executor = PendingExecutor()
        runtime = self.make_runtime(
            Mock(),
            lambda: 'Linear Rec.709',
            create_job=Mock(),
            scheduler=scheduler,
            analysis_executor=executor,
        )
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree)
        route = {"owner_kind": "compositor", "capture_signature": "frame",
                 "source_signature": "source"}
        key = runtime._task_key(1)
        with (patch.object(self.runtime.routes, "describe_vectorscope", return_value=route),
              patch.object(self.runtime, "capture_loaded_image", return_value=pixels)):
            self.observe(runtime, node)
            scheduler.advance()
            self.assertIsNotNone(runtime.analysis_active)
            self.assertTrue(executor.futures[0].set_running_or_notify_cancel())

            scheduler.set_phase("changing")
            scheduler.discard_ordinary()
            self.assertFalse(scheduler.has(key))
            runtime.reset()

            self.assertTrue(scheduler.has(key))
            self.assertEqual(scheduler._tasks[key].resources, ())
            scheduler.set_phase("ready")
            executor.futures[0].set_result(SimpleNamespace(
                value=SimpleNamespace(vectorscope=None, tone_histogram=None, appearance=None),
                timings=(), started=0, finished=0,
            ))
            now[0] += 0.02
            scheduler.advance()

        self.assertIsNone(runtime.analysis_active)
        self.assertFalse(scheduler.has(key))
        self.assertNotIn(1, runtime._input_analyses)
        self.assertIsNone(runtime.demand(1))
        runtime.finish_shutdown()

    def test_pixel_analysis_runs_off_main_thread_and_publishes_on_main(self):
        pixels = np.ones((8, 8, 4), dtype=np.float32)
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree)
        executor = self.thread_pool_executor(
            max_workers=1, thread_name_prefix="vectorscope-test",
        )
        runtime = self.make_runtime(
            Mock(),
            lambda: 'Linear Rec.709',
            create_job=Mock(),
            analysis_executor=executor,
        )
        route = {"owner_kind": "compositor", "capture_signature": "frame",
                 "source_signature": "source"}
        entered = threading.Event()
        resume = threading.Event()
        worker_threads = []
        publication_threads = []
        analyze_pixels = self.runtime._analyze_pixels

        def blocked_analysis(settings, samples, **options):
            worker_threads.append(threading.get_ident())
            entered.set()
            if not resume.wait(5):
                raise TimeoutError("test analysis worker was not released")
            return analyze_pixels(settings, samples, **options)

        runtime.on_display = lambda _editors: publication_threads.append(
            threading.get_ident(),
        )
        try:
            with (patch.object(self.runtime.routes, "describe_vectorscope",
                               return_value=route),
                  patch.object(self.runtime, "capture_loaded_image", return_value=pixels),
                  patch.object(self.runtime, "_analyze_pixels",
                               side_effect=blocked_analysis)):
                self.observe(runtime, node)
                self.assertTrue(runtime.poll())
                self.assertTrue(entered.wait(1))
                self.assertTrue(runtime.poll())
                self.assertEqual(self.input_result(self.observe(runtime, node))[1],
                                 "updating")
                main_thread = threading.get_ident()
                self.assertEqual(len(worker_threads), 1)
                self.assertNotEqual(worker_threads[0], main_thread)

                resume.set()
                runtime.analysis_active.future.result(timeout=5)
                self.assertFalse(runtime.poll())
                trace, status, error = self.input_result(self.observe(runtime, node))

            self.assertEqual((status, error), ("current", None))
            self.assertEqual(trace.shape, (self.analysis.SIZE, self.analysis.SIZE, 4))
            self.assertTrue(publication_threads)
            self.assertEqual(set(publication_threads), {main_thread})
        finally:
            resume.set()
            if runtime.analysis_active is not None:
                runtime.analysis_active.future.result(timeout=5)
            runtime.finish_shutdown()

    def test_released_scope_discards_late_analysis_completion(self):
        pixels = np.ones((8, 8, 4), dtype=np.float32)
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree)
        executor = self.thread_pool_executor(
            max_workers=1, thread_name_prefix="vectorscope-test",
        )
        runtime = self.make_runtime(
            Mock(),
            lambda: 'Linear Rec.709',
            create_job=Mock(),
            analysis_executor=executor,
        )
        route = {"owner_kind": "compositor", "capture_signature": "frame",
                 "source_signature": "source"}
        entered = threading.Event()
        resume = threading.Event()
        analyze_pixels = self.runtime._analyze_pixels

        def blocked_analysis(settings, samples, **options):
            entered.set()
            if not resume.wait(5):
                raise TimeoutError("test analysis worker was not released")
            return analyze_pixels(settings, samples, **options)

        try:
            with (patch.object(self.runtime.routes, "describe_vectorscope",
                               return_value=route),
                  patch.object(self.runtime, "capture_loaded_image", return_value=pixels),
                  patch.object(self.runtime, "_analyze_pixels",
                               side_effect=blocked_analysis)):
                self.observe(runtime, node)
                self.assertTrue(runtime.poll())
                self.assertTrue(entered.wait(1))
                runtime.release(1)
                resume.set()
                with self.assertRaises(CancelledError):
                    runtime.analysis_active.future.result(timeout=5)
                self.assertFalse(runtime.poll())
                self.assertNotIn(1, runtime._input_analyses)
                self.assertNotIn(1, runtime.analysis_caches)
                self.assertFalse(runtime.scheduler.busy)
        finally:
            resume.set()
            if runtime.analysis_active is not None:
                runtime.analysis_active.future.result(timeout=5)
            runtime.finish_shutdown()

    def test_retired_capture_keeps_its_original_plot_priority(self):
        scheduler = self.scheduler()
        runtime = self.make_runtime(
            Mock(),
            lambda: None,
            create_job=Mock(),
            scheduler=scheduler,
        )
        runtime._start = Mock()
        runtime._dispatch(1, self.policy.Event(
            "request", capture_signature="scope", source_signature="source",
            analysis_signature="analysis",
        ))
        ticket = runtime.demand(1)
        runtime._dispatch_ticket(ticket, "schedule")
        runtime._dispatch_ticket(ticket, "started")
        scope_key = runtime._task_key(ticket.key)
        original_serial = scheduler._tasks[scope_key].serial
        scheduler.submit("newer foreground plot", "plot", lambda: None)

        runtime._dispatch_ticket(ticket, "deferred", resume=True)

        self.assertEqual(scheduler._tasks[scope_key].serial, original_serial)
        self.assertEqual(tuple(runtime.queued), (1,))

    def test_uncached_plot_waits_for_gpu_resource_and_cached_plot_runs_independently(self):
        scheduler = self.scheduler()
        resource_ready = Mock(side_effect=(False, True))
        runtime = self.make_runtime(
            Mock(),
            lambda: None,
            create_job=Mock(),
            scheduler=scheduler,
            resource_ready=resource_ready,
        )
        runtime._advance_scheduled = Mock(return_value=None)
        runtime._dispatch(1, self.policy.Event(
            "request", capture_signature="uncached", source_signature="source",
            analysis_signature="analysis",
        ))
        key = runtime._task_key(1)

        self.assertEqual(scheduler._tasks[key].resources, ("gpu",))
        scheduler.advance()
        resource_ready.assert_called_once_with()
        runtime._advance_scheduled.assert_not_called()
        self.assertIs(scheduler._resource_owners["gpu"], scheduler._tasks[key])

        scheduler.wake(key)
        scheduler.advance()
        runtime._advance_scheduled.assert_called_once_with(1)
        self.assertNotIn("gpu", scheduler._resource_owners)

        cached_scheduler = self.scheduler()
        cached_ready = Mock(return_value=False)
        cached_runtime = self.make_runtime(
            Mock(),
            lambda: None,
            create_job=Mock(),
            scheduler=cached_scheduler,
            resource_ready=cached_ready,
        )
        cached_runtime._advance_scheduled = Mock(return_value=None)
        cached_runtime._remember_samples(
            "cached", np.ones((1, 1, 4), dtype=np.float32),
        )
        cached_runtime._dispatch(2, self.policy.Event(
            "request", capture_signature="cached", source_signature="source",
            analysis_signature="analysis",
        ))
        cached_key = cached_runtime._task_key(2)

        self.assertEqual(cached_scheduler._tasks[cached_key].resources, ())
        cached_scheduler.advance()
        cached_ready.assert_not_called()
        cached_runtime._advance_scheduled.assert_called_once_with(2)

    def test_runtime_release_rejects_late_success_and_advances_queue(self):
        first, second = Mock(), Mock()
        pixels = np.ones((1, 1, 4), dtype=np.float32)
        first.advance.side_effect = [None, {"rgba": pixels}]
        second.advance.return_value = {"rgba": pixels.copy()}
        first.retired.return_value = second.retired.return_value = True
        backend = Mock()
        backend.create_job.side_effect = [first, second]
        tree = self.changed_id(100, "CompositorNodeTree")
        nodes = [self.changed_id(key, "Grade", id_data=tree) for key in (1, 2)]
        route = {"owner_kind": "compositor", "capture_signature": "frame",
                 "source_signature": "source"}
        with tempfile.TemporaryDirectory() as directory:
            roots = []

            def snapshot(_route):
                root = Path(directory) / str(len(roots))
                root.mkdir()
                roots.append(root)
                return root, root / "snapshot.blend", []

            runtime = self.make_runtime(
                snapshot,
                lambda: 'Linear Rec.709',
                create_job=backend.create_job,
            )
            with (patch.object(self.runtime.routes, "describe_vectorscope", return_value=route),
                  patch.object(self.runtime, "capture_loaded_image", return_value=None)):
                self.observe(runtime, nodes[0])
                self.observe(runtime, nodes[1], key=2)
                self.assertEqual(backend.create_job.call_count, 0)
                self.assertTrue(runtime.poll())
                self.assertTrue(runtime.poll())
                runtime.release(1)
                first.cancel.assert_called_once_with()
                self.assertTrue(roots[0].is_dir())
                self.assertTrue(runtime.poll())
                self.assertFalse(roots[0].exists())
                self.assertEqual(backend.create_job.call_count, 1)
                self.assertEqual(runtime._input_analyses, {})
                self.assertEqual(runtime.appearance_plots, {})
                self.assertEqual(len(runtime.samples), 0)
                self.assertTrue(runtime.poll())
                self.assertEqual(backend.create_job.call_count, 2)
                self.assertFalse(runtime.poll())
                self.assertFalse(roots[1].exists())
                trace, status, error = self.input_result(self.observe(runtime, nodes[1], key=2))
                self.assertIsNotNone(trace)
                self.assertEqual((status, error), ("current", None))

    def test_tone_switch_and_edits_reuse_the_linear_capture(self):
        pixels = np.ones((2, 2, 4), dtype=np.float32)
        pixels[..., :3] = .25  # 203-nit white is fixed for every curve.
        backend = Mock()
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree, pg_use_bake=False)
        runtime = self.make_runtime(
            Mock(),
            lambda: 'Linear Rec.709',
            create_job=backend.create_job,
        )
        route = {"owner_kind": "compositor", "capture_signature": "frame one",
                 "source_signature": "source"}
        tone = self.kernel.ToneSettings()
        edited = replace(tone, input_ev=(0., .75, 0.))
        with (patch.object(self.runtime.routes, "describe_vectorscope", return_value=route),
              patch.object(self.runtime, "capture_loaded_image", return_value=pixels) as capture):
            self.assertEqual(self.input_result(self.observe(runtime, node)),
                             (None, "updating", None))
            self.assertFalse(runtime.poll())
            self.assertEqual(runtime.tone_changed(node), (1,))

            first, status, error = self.input_result(self.observe(runtime, node, tone=tone))
            self.assertEqual((status, error), ("current", None))
            self.assertEqual(first.shape, (128,))
            self.assertEqual(runtime.tone_changed(node), (1,))
            self.assertEqual(runtime.linear_changed(node), (1,))

            second, status, error = self.input_result(self.observe(runtime, node, tone=edited))
            self.assertEqual((status, error), ("current", None))
            self.assertFalse(np.array_equal(second, first))

            route["capture_signature"] = "frame two"
            updating = self.observe(runtime, node)
            self.assertEqual((updating.status, updating.error), ("updating", None))
            self.assertIsNone(updating.rgba)
            self.assertEqual(capture.call_count, 1)
            self.assertFalse(runtime.poll())
            trace, status, error = self.input_result(self.observe(runtime, node))
            self.assertEqual(trace.shape[-1], 4)
            self.assertEqual((status, error), ("current", None))
            self.assertEqual(capture.call_count, 2)
            backend.create_job.assert_not_called()

    def test_pending_capture_publishes_the_latest_stage(self):
        job = Mock()
        job.retired.return_value = True
        job.advance.return_value = {"rgba": np.ones((1, 1, 4), dtype=np.float32)}
        backend = Mock()
        backend.create_job.return_value = job
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree, pg_use_bake=True)
        runtime = self.make_runtime(
            lambda _route: (None, 'snapshot.blend', []),
            lambda: 'Linear Rec.709',
            create_job=backend.create_job,
            analysis_executor=ImmediateExecutor(),
        )
        route = {"owner_kind": "compositor", "capture_signature": "frame",
                 "source_signature": "source"}
        tone = self.kernel.ToneSettings()
        with (patch.object(self.runtime.routes, "describe_vectorscope", return_value=route),
              patch.object(self.runtime, "capture_loaded_image", return_value=None)):
            self.assertEqual(self.input_result(self.observe(runtime, node)),
                             (None, "updating", None))
            self.assertTrue(runtime.poll())
            self.assertEqual(self.input_result(self.observe(runtime, node, tone=tone)),
                             (None, "updating", None))
            self.assertTrue(runtime.poll())
            self.assertFalse(runtime.poll())
            histogram, status, error = self.input_result(self.observe(runtime, node, tone=tone))
            self.assertEqual(histogram.shape, (128,))
            self.assertEqual((status, error), ("current", None))
            backend.create_job.assert_called_once()

    def test_grade_edit_uses_selected_grade_readiness_without_recapture(self):
        pixels = np.ones((2, 2, 4), dtype=np.float32)
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree, pg_use_bake=False, mute=False)
        create_job = Mock()
        scheduler = self.scheduler()
        grade_key = ("grade-consistency", 1)
        stack_key = ("stack-consistency", 1)
        grade_consistency = Mock(return_value=None)
        stack_consistency = Mock(return_value=None)
        upstream_ready = Mock(return_value=True)
        prerequisites = [()]
        runtime = self.make_runtime(
            lambda _route: (None, 'snapshot.blend', []),
            lambda: 'Linear Rec.709',
            create_job=create_job,
            scheduler=scheduler,
            upstream_ready=upstream_ready,
            consistency_keys=lambda _grades: prerequisites[0],
        )
        route = {"owner_kind": "compositor", "capture_signature": "source",
                 "source_signature": "source"}
        tone = self.kernel.ToneSettings()
        with (patch.object(self.runtime.routes, "describe_vectorscope", return_value=route),
              patch.object(self.runtime, "capture_loaded_image", return_value=pixels)):
            self.observe(runtime, node, tone=tone)
            scheduler.advance()
            trace, status, error = self.observe_appearance(runtime, node, tone=tone)
            self.assertIsInstance(trace, self.appearance_scope.AppearanceScope)
            self.assertEqual((status, error), ("current", None))
            old_trace = trace
            old_histogram = runtime._input_analyses[1][1].tone_histogram
            prerequisites[0] = (grade_key, stack_key)
            scheduler.submit(grade_key, "consistency", grade_consistency)
            scheduler.submit(stack_key, "consistency", stack_consistency)
            changed_tone = self.kernel.ToneSettings(midtone_contrast=1)
            upstream_ready.reset_mock()
            self.observe(runtime, node, tone=changed_tone)
            task = scheduler._tasks[runtime._task_key(1)]
            self.assertEqual(task.prerequisites, ())
            self.assertEqual(task.resources, ())
            upstream_ready.assert_not_called()
            scheduler.advance()
            updated = self.observe_appearance(runtime, node, tone=changed_tone)
            self.assertEqual(updated[1], "current")
            self.assertIsNot(updated[0], old_trace)
            self.assertIsNot(runtime._input_analyses[1][1].tone_histogram, old_histogram)
            grade_consistency.assert_not_called()
            stack_consistency.assert_not_called()
            upstream_ready.assert_not_called()

            intermediate_tone = self.kernel.ToneSettings(midtone_contrast=-2)
            self.observe(runtime, node, tone=intermediate_tone)
            intermediate_ticket = runtime.demand(1)
            intermediate_result = runtime.payloads[1].evaluate(pixels).value
            plot_key = runtime._task_key(1)
            plot_serial = scheduler._tasks[plot_key].serial

            self.observe(runtime, node, tone=tone)
            self.assertEqual(scheduler._tasks[plot_key].serial, plot_serial)
            restored = self.observe(runtime, node, tone=changed_tone)
            self.assertEqual((restored.status, restored.appearance_status), ("current", "current"))
            self.assertIs(restored.appearance, updated[0])
            self.assertFalse(scheduler.has(plot_key))
            self.observe(runtime, node, tone=self.kernel.ToneSettings(midtone_contrast=2))
            latest_tone = self.kernel.ToneSettings(midtone_contrast=-1)
            plot_serial = scheduler._tasks[plot_key].serial
            self.observe(runtime, node, tone=latest_tone)
            self.assertEqual(scheduler._tasks[plot_key].serial, plot_serial)
            self.assertEqual(scheduler._tasks[plot_key].resources, ())

            runtime._publish_appearance(intermediate_ticket, intermediate_result)
            retained = runtime.display_state(
                1, node, frame=self.FRAME, stage="TONE",
            )
            self.assertEqual(retained.appearance_status, "retained")
            # Restoring the cached result published a newer generation.
            self.assertIs(retained.appearance, updated[0])

            scheduler.advance()
            final = self.observe_appearance(runtime, node, tone=latest_tone)
            self.assertEqual(final[1], "current")
            self.assertIsNot(final[0], intermediate_result.appearance)
            self.assertEqual(runtime.display_state(1, node, frame=self.FRAME,
                                                   stage="TONE").tone_histogram.shape, (128,))

            node.pg_use_bake = True
            route["capture_output"] = True
            route["capture_signature"] = "baked"
            self.assertEqual(self.observe_appearance(runtime, node, tone=tone)[1], "retained")
            task = scheduler._tasks[runtime._task_key(1)]
            self.assertEqual(task.prerequisites, (grade_key, stack_key))
            for _ in range(3):
                scheduler.advance()
            self.assertEqual(self.observe_appearance(runtime, node, tone=tone)[1], "current")
        create_job.assert_not_called()
        grade_consistency.assert_called_once()
        stack_consistency.assert_called_once()

    def test_route_error_keeps_editor_bound_and_retries(self):
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree)
        runtime = self.make_runtime(
            Mock(),
            lambda: 'Linear Rec.709',
            create_job=Mock(),
        )
        route = {"owner_kind": "compositor", "capture_signature": "frame",
                 "source_signature": "source"}
        with patch.object(self.runtime.routes, "describe_vectorscope",
                          side_effect=[ValueError("Busy viewport"), route]):
            self.assertEqual(self.input_result(self.observe(runtime, node)),
                             (None, "error", "Busy viewport"))
            self.assertTrue(runtime.has_editor(1))
            self.assertEqual(runtime.linear_changed(node), (1,))
            state = runtime.display_state(1, node, frame=self.FRAME, stage="LINEAR")
            self.assertEqual(self.input_result(state), (None, "updating", None))
            self.assertEqual(self.input_result(self.observe(runtime, node)),
                             (None, "updating", None))

    def test_shutdown_retries_failed_withdrawal_and_retires_analysis_turn(self):
        runtime, node, executor, _route, _capture = self.pending_scope()
        self.observe(runtime, node)
        runtime.poll()
        self.assertTrue(runtime.scheduler.busy)
        with patch.object(runtime, "reset", side_effect=RuntimeError("withdrawal")):
            with self.assertRaisesRegex(RuntimeError, "withdrawal"):
                runtime.begin_shutdown()
        runtime.begin_shutdown()
        self.assert_no_demands(runtime)
        self.assertTrue(executor.futures[0].cancelled())
        runtime.finish_shutdown()
        self.assertFalse(runtime.scheduler.busy)
        self.assertIsNone(runtime.analysis_active)

    def test_shutdown_preserves_snapshot_until_capture_retires(self):
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree)
        job = Mock()
        job.retired.return_value = False
        route = {"owner_kind": "compositor", "capture_signature": "frame",
                 "source_signature": "source"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "capture"
            root.mkdir()
            runtime = self.make_runtime(
                lambda _route: (root, root / 'snapshot.blend', []),
                lambda: 'Linear Rec.709',
                create_job=Mock(return_value=job),
            )
            with (patch.object(self.runtime.routes, "describe_vectorscope", return_value=route),
                  patch.object(self.runtime, "capture_loaded_image", return_value=None)):
                self.observe(runtime, node)
                self.assertTrue(runtime.poll())
            runtime.begin_shutdown()
            runtime.begin_shutdown()
            job.cancel.assert_called_once_with()
            with self.assertRaisesRegex(RuntimeError, "before capture retirement"):
                runtime.finish_shutdown()
            self.assertTrue(root.is_dir())
            self.assertIsNotNone(runtime.active)
            job.retired.return_value = True
            runtime.finish_shutdown()
            self.assertFalse(root.exists())
            self.assertIsNone(runtime.active)
            self.assertFalse(runtime.scheduler.busy)

    def test_active_capture_keeps_the_tone_payload_for_its_request(self):
        pixels = np.array([[[.18, .12, .08, 1.], [.42, .2, .1, .5]],
                           [[.04, .03, .02, 1.], [.8, .7, .6, 0.]]], dtype=np.float32)
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree, pg_use_bake=False, mute=False)
        job = Mock()
        job.retired.return_value = True
        job.advance.return_value = {"rgba": pixels}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "capture"
            root.mkdir()
            runtime = self.make_runtime(
                lambda _route: (root, root / 'snapshot.blend', []),
                lambda: 'Linear Rec.709',
                create_job=Mock(return_value=job),
            )
            route = {"owner_kind": "compositor", "capture_signature": "frame",
                     "source_signature": "source"}
            original_tone = self.kernel.ToneSettings(midtone_contrast=0)
            edited_tone = self.kernel.ToneSettings(midtone_contrast=1)
            with (patch.object(self.runtime.routes, "describe_vectorscope",
                               return_value=route),
                  patch.object(self.runtime, "capture_loaded_image", return_value=None)):
                self.observe(runtime, node, tone=original_tone)
                self.assertTrue(runtime.poll())
                original_ticket = runtime.demand(1)
                original_payload = runtime.payloads[1]
                self.assertIs(runtime.active.payload, original_payload)

                self.observe(runtime, node, tone=edited_tone)
                self.assertIsNot(runtime.payloads[1], original_payload)
                self.assertTrue(runtime.poll())

                cached_ticket, cached_result = runtime._input_analyses[1]
                expected_result = original_payload.evaluate(pixels).value
                self.assertEqual(cached_ticket, original_ticket)
                np.testing.assert_array_equal(
                    cached_result.tone_histogram, expected_result.tone_histogram,
                )
                np.testing.assert_array_equal(
                    cached_result.appearance.rgba, expected_result.appearance.rgba,
                )
                retained = runtime.display_state(
                    1, node, frame=self.FRAME, stage="TONE",
                )
                self.assertEqual(retained.appearance_status, "retained")
                self.assertIs(retained.appearance, cached_result.appearance)
                self.assertFalse(runtime.poll())
                self.assertEqual(
                    runtime._input_analyses[1][0], runtime.demand(1),
                )
                self.observe_appearance(runtime, node, tone=edited_tone)
                latest = runtime.display_state(
                    1, node, frame=self.FRAME, stage="TONE",
                )
                self.assertEqual(latest.appearance_status, "current")

    def test_same_source_appearance_completion_survives_pending_revision(self):
        pixels = np.array([[[.18, .12, .08, 1.], [.42, .2, .1, .5]],
                           [[.04, .03, .02, 1.], [.8, .7, .6, 0.]]], dtype=np.float32)
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree, pg_use_bake=False, mute=False)
        runtime = self.make_runtime(
            Mock(),
            lambda: 'Linear Rec.709',
            create_job=Mock(),
        )
        route = {"owner_kind": "compositor", "capture_signature": "frame",
                 "source_signature": "source"}
        tone = self.kernel.ToneSettings(midtone_contrast=0)
        with (patch.object(self.runtime.routes, "describe_vectorscope", return_value=route),
              patch.object(self.runtime, "capture_loaded_image", return_value=pixels)):
            self.observe_appearance(runtime, node, tone=tone)
            runtime.poll()
            state = self.observe_appearance(runtime, node, tone=tone)
            self.assertEqual(state[1], "current")
            previous = state[0]
            ticket = runtime.demand(1)
            result = runtime.payloads[1].evaluate(pixels).value

            self.assertEqual(runtime.tone_changed(node), (1,))
            runtime._publish_appearance(ticket, result)

            retained = runtime.display_state(
                1, node, frame=self.FRAME, stage="TONE",
            )
            self.assertIsNot(retained.appearance, previous)
            self.assertEqual(retained.appearance_status, "retained")
            self.assertIs(retained.appearance, result.appearance)

    def test_appearance_uses_cached_final_grade_result(self):
        pixels = np.array([[[.18, .12, .08, 1.], [.42, .2, .1, .5]],
                           [[.04, .03, .02, 1.], [.8, .7, .6, 0.]]], dtype=np.float32)
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree, pg_use_bake=False, mute=False)
        create_job = Mock()
        runtime = self.make_runtime(
            lambda _route: (None, 'snapshot.blend', []),
            lambda: 'Linear Rec.709',
            create_job=create_job,
        )
        frame = "first frame"

        def describe(*_args, **_kwargs):
            return {"owner_kind": "compositor", "capture_signature": frame,
                    "source_signature": frame, "capture_output": bool(node.pg_use_bake)}

        def dragging(tone=None):
            return self.observe_appearance(runtime, node, dragging=True, tone=tone)

        with (patch.object(self.runtime.routes, "describe_vectorscope", side_effect=describe),
              patch.object(self.runtime, "capture_loaded_image",
                           return_value=pixels) as capture_loaded_image):
            self.assertEqual(dragging(), (None, "updating", None))
            runtime.poll()
            trace, status, error = dragging()
            self.assertIsInstance(trace, self.appearance_scope.AppearanceScope)
            self.assertEqual((status, error), ("current", None))
            self.assertEqual(dragging(), (trace, "current", None))

            previous_histogram = runtime._input_analyses[1][1].tone_histogram
            previous_trace = trace
            edited_tone = self.kernel.ToneSettings(midtone_contrast=1)
            runtime.tone_changed(node)
            edited_trace, status, error = dragging(edited_tone)
            self.assertEqual((status, error), ("current", None))
            self.assertIsNot(edited_trace, previous_trace)
            refreshed = dragging(edited_tone)
            self.assertEqual(refreshed[1:], ("current", None))
            self.assertIsNot(refreshed[0], previous_trace)
            self.assertIsNot(runtime._input_analyses[1][1].tone_histogram, previous_histogram)
            self.assertEqual(capture_loaded_image.call_count, 1)

            frame = "second frame"
            self.assertEqual(self.observe_appearance(runtime, node, dragging=True,
                                                     tone=edited_tone)[1], "updating")
            runtime.poll()
            changed_trace, status, error = self.observe_appearance(
                runtime, node, dragging=True, tone=edited_tone,
            )
            self.assertIsInstance(changed_trace, self.appearance_scope.AppearanceScope)
            self.assertEqual((status, error), ("current", None))
            self.assertIsNot(changed_trace, refreshed[0])
            node.mute = True
            bypass_trace, status, error = dragging(edited_tone)
            self.assertEqual((status, error), ("current", None))
            expected = self.runtime._analyze_pixels(
                self._grade_settings, pixels, stage="TONE", final_pixels=True,
            ).value.appearance
            np.testing.assert_array_equal(bypass_trace.rgba, expected.rgba)
            node.mute = False
            node.pg_use_bake = True
            frame = "baked output"
            self.assertEqual(dragging(edited_tone)[1], "updating")
            runtime.poll()
            baked_trace, status, error = dragging(edited_tone)
            self.assertEqual((status, error), ("current", None))
            np.testing.assert_array_equal(baked_trace.rgba, expected.rgba)
            node.pg_use_bake = False

            panel_trace, panel_status, panel_error = self.observe_appearance(
                runtime, node, dragging=False, tone=edited_tone,
            )
            self.assertIsInstance(panel_trace, self.appearance_scope.AppearanceScope)
            self.assertEqual((panel_status, panel_error), ("current", None))
            runtime.reset()
        create_job.assert_not_called()

    def test_identical_analysis_is_republished_for_a_new_revision(self):
        pixels = np.array([[[.18, .12, .08, 1.], [.42, .2, .1, .5]],
                           [[.04, .03, .02, 1.], [.8, .7, .6, 0.]]], dtype=np.float32)
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree, pg_use_bake=False, mute=False)
        runtime = self.make_runtime(
            Mock(), lambda: "Linear Rec.709", create_job=Mock(),
            analysis_executor=ImmediateExecutor(),
        )
        route = {"owner_kind": "compositor", "capture_signature": "frame",
                 "source_signature": "source"}
        with (patch.object(self.runtime.routes, "describe_vectorscope", return_value=route),
              patch.object(self.runtime, "capture_loaded_image", return_value=pixels) as capture,
              patch.object(runtime.analysis_executor, "submit",
                           wraps=runtime.analysis_executor.submit) as analyze):
            self.observe_appearance(runtime, node)
            runtime.poll()
            first = self.observe_appearance(runtime, node)
            self.assertEqual(
                first[1], "current",
                (first, runtime.scope_states, runtime._input_analyses,
                 runtime.appearance_plots),
            )
            prior_ticket = runtime.demand(1)
            prior_analysis = runtime._input_analyses[1][1]
            analyze.reset_mock()
            for index in range(self.runtime.CACHE_LIMIT):
                runtime._remember_samples(str(index), pixels)
            self.assertIsNone(runtime._cached_samples(prior_ticket.capture_signature))
            runtime.upstream_ready = Mock(return_value=False)

            self.assertEqual(runtime.tone_changed(node), (1,))
            repeated = self.observe(runtime, node, tone=self._grade_settings.tone)

            self.assertEqual((repeated.status, repeated.appearance_status), ("current", "current"))
            self.assertIs(repeated.appearance, first[0])
            self.assertIs(repeated.tone_histogram, prior_analysis.tone_histogram)
            self.assertEqual(runtime.demand(1).capture_signature, prior_ticket.capture_signature)
            self.assertEqual(runtime.demand(1).source_generation, prior_ticket.source_generation)
            self.assertIs(runtime._input_analyses[1][1], prior_analysis)
            analyze.assert_not_called()
            capture.assert_called_once()

    def test_cached_input_survives_successive_appearance_evaluations(self):
        runtime = self.make_runtime(
            None,
            None,
            create_job=Mock(),
        )
        pixels = np.ones((1, 1, 4), dtype=np.float32)
        runtime._remember_samples("input", pixels.copy())
        for index in range(self.runtime.CACHE_LIMIT + 1):
            self.assertIsNotNone(runtime._cached_samples("input"))
            runtime._remember_samples(f"appearance {index}", pixels.copy())
        self.assertIn("input", runtime.samples)
        self.assertNotIn("appearance 0", runtime.samples)
        self.assertEqual(len(runtime.samples), self.runtime.CACHE_LIMIT)

    def make_watch_runtime(self, watch, dependencies):
        runtime = self.make_runtime(
            None,
            None,
            create_job=Mock(),
        )
        runtime.dependencies = {1: frozenset(dependencies)}
        runtime.watches = {1: watch}
        runtime.source_epochs = {1: next(runtime.epoch)}
        return runtime

    @staticmethod
    def changed_id(pointer, kind, **attributes):
        value = SimpleNamespace(
            bl_rna=SimpleNamespace(identifier=kind),
            as_pointer=lambda: pointer,
        )
        for name, item in attributes.items():
            setattr(value, name, item)
        return value

    def test_shader_tree_updates_skip_only_when_coverage_proof_passes(self):
        pointer = 23
        watch_type = self.runtime._ScopeWatch
        covered = watch_type(frozenset(), {}, frozenset({pointer}), 31, pointer,
                             True, True, "material", False)
        runtime = self.make_watch_runtime(covered, (pointer,))
        tree = self.changed_id(pointer, "NodeTree")
        self.assertEqual(runtime.invalidate(None, (tree,)), ())
        self.assertEqual(runtime.source_epochs[1], 1)

        unproven = watch_type(frozenset(), {}, frozenset({pointer}), 31, pointer,
                              True, False, "material", False)
        runtime = self.make_watch_runtime(unproven, (pointer,))
        self.assertEqual(runtime.invalidate(None, (tree,)), (1,))
        self.assertEqual(runtime.source_epochs[1], 1)
        self.assertEqual(runtime.revisions[1], 1)

    def test_external_shader_tree_update_requests_route_recheck_without_forcing_recapture(self):
        pointer = 29
        watch = self.runtime._ScopeWatch(
            frozenset(), {}, frozenset({23}), 31, 23,
            True, True, "material", False,
        )
        runtime = self.make_watch_runtime(watch, (pointer,))
        tree = self.changed_id(pointer, "NodeTree")

        self.assertEqual(runtime.invalidate(None, (tree,)), (1,))
        self.assertEqual(runtime.source_epochs[1], 1)
        self.assertEqual(runtime.revisions[1], 1)

    def test_target_grade_and_kernel_updates_do_not_invalidate_input_capture(self):
        watch_type = self.runtime._ScopeWatch
        image_pointer = 43
        target_grade_pointer = 47
        target_kernel_pointer = 53
        watch = watch_type(
            frozenset({image_pointer}), {}, frozenset({41}), 31, 41,
            True, True, "material", False,
            target_grade_pointer, target_kernel_pointer,
        )
        runtime = self.make_watch_runtime(
            watch, (image_pointer, target_grade_pointer, target_kernel_pointer),
        )
        grade_data = self.changed_id(target_grade_pointer, "NodeTree")
        kernel = self.changed_id(target_kernel_pointer, "NodeTree")
        superseded_kernel = self.changed_id(59, "NodeTree")

        self.assertEqual(runtime.invalidate(
            None, (grade_data, kernel, superseded_kernel),
        ), ())
        self.assertEqual(runtime.source_epochs[1], 1)

        image = self.changed_id(image_pointer, "Image")
        self.assertEqual(runtime.invalidate(None, (image,)), (1,))
        self.assertEqual(runtime.source_epochs[1], 2)

    def test_current_and_former_outputs_used_as_inputs_remain_observable(self):
        runtime, node, _executor, route, _capture = self.pending_scope()
        route["owner_kind"] = "material"
        shared = self.changed_id(47, "NodeTree", session_uid=201)
        former = self.changed_id(53, "NodeTree", session_uid=202)
        inputs = []

        def describe(*_args, dependencies, watch, **_options):
            dependencies.extend(inputs)
            watch.update(target_grade_pointer=47, target_kernel_pointer=61 if inputs else 53)
            return route

        self.runtime.routes.describe_vectorscope.side_effect = describe
        self.observe(runtime, node)
        self.assertEqual(runtime.watches[1].output_only_pointers, {47, 53})
        self.assertEqual(runtime.invalidate(None, (shared, former)), ())
        inputs.extend((shared, former))
        self.observe(runtime, node)
        self.assertEqual(runtime.watches[1].output_only_pointers, {61})
        self.assertEqual(runtime.invalidate(None, (shared,)), (1,))
        self.assertEqual(runtime.invalidate(None, (former,)), (1,))

    def test_same_route_replacement_fences_in_flight_tone_and_playback_results(self):
        runtime, node, executor, route, capture = self.pending_scope()
        image = self.changed_id(43, "Image", session_uid=100)

        def describe(*_args, dependencies, **_options):
            dependencies.append(image)
            return route

        self.runtime.routes.describe_vectorscope.side_effect = describe
        tone = self._grade_settings.tone
        self.observe(runtime, node, tone=tone)
        runtime.poll()
        original = runtime.demand(1)
        # A completion is waiting to be consumed when the ID is replaced.
        executor.complete()
        image.session_uid += 1
        self.observe(runtime, node, tone=tone)
        self.assertNotEqual(runtime.demand(1).capture_signature, original.capture_signature)
        runtime.poll()
        pending = self.observe(runtime, node, tone=tone)
        self.assertEqual((pending.status, pending.appearance_status), ("updating", "updating"))
        self.assertIsNone(pending.tone_histogram)
        self.assertIsNone(pending.appearance)
        runtime.poll()
        self.assertEqual(capture.call_count, 2)
        executor.complete()
        runtime.poll()
        current = self.observe(runtime, node, tone=tone)
        self.assertEqual((current.status, current.appearance_status), ("current", "current"))

        runtime.playback_begin(self.FRAME[0])
        self.assertIn(1, runtime.playback_inputs)
        image.session_uid += 1
        withdrawn = self.observe(runtime, node, tone=tone)
        self.assertFalse(runtime.playback_inputs)
        self.assert_no_demands(runtime)
        self.assertIsNone(withdrawn.tone_histogram)
        self.assertIsNone(withdrawn.appearance)
        self.assertEqual(capture.call_count, 2)
        runtime.playback_end(self.FRAME[0])
        self.observe(runtime, node, tone=tone)
        runtime.poll()
        self.assertEqual(capture.call_count, 3)

    def test_queued_capture_cannot_read_rewired_pixels_as_the_original_source(self):
        scheduler = self.scheduler()
        runtime, node, executor, route, capture = self.pending_scope(scheduler=scheduler)
        self.observe_appearance(runtime, node)
        ticket = runtime.demand(1)
        route["capture_signature"] = "rewired"
        scheduler.advance()
        capture.assert_not_called()
        runtime.snapshot_scope.assert_not_called()
        self.assertFalse(runtime.scheduler.busy)
        self.assertEqual(runtime.queued[1].ticket, ticket)
        self.assertFalse(runtime.samples)
        self.assertFalse(executor.calls)
        # The route can revert before the next editor observation.
        route["capture_signature"] = "frame"
        scheduler.wake(runtime._task_key(1))
        scheduler.advance()
        capture.assert_called_once()
        executor.complete()
        scheduler.wake(runtime._task_key(1))
        scheduler.advance()
        state = runtime.display_state(1, node, frame=self.FRAME, stage="TONE")
        self.assertEqual((state.status, state.appearance_status), ("current", "current"))

    def test_replaced_id_after_scheduling_blocks_same_signature_readback(self):
        runtime, node, executor, route, capture = self.pending_scope()
        image = self.changed_id(43, "Image", session_uid=100)

        def describe(*_args, dependencies, **_options):
            dependencies.append(image)
            return route

        self.runtime.routes.describe_vectorscope.side_effect = describe
        self.observe(runtime, node)
        before = runtime.demand(1)
        image.session_uid += 1
        runtime.poll()
        capture.assert_not_called()
        self.assertFalse(executor.calls)
        self.assertFalse(runtime.samples)
        self.observe(runtime, node)
        self.assertNotEqual(runtime.demand(1).capture_signature, before.capture_signature)
        runtime.poll()
        capture.assert_called_once()
        self.assertIn(("SimpleNamespace", 101), capture.call_args.kwargs["input_identities"])

    def test_another_editors_inspection_blocks_baked_snapshot(self):
        runtime, node, _executor, route, capture = self.pending_scope()
        node.pg_use_bake = True
        selector = SimpleNamespace(default_value=0.)
        node.inputs = {"Affected Only": selector}

        def describe(*_args, inspect_output, **_options):
            return dict(route, capture_signature="inspection" if inspect_output else "baked",
                        capture_output=not inspect_output)

        self.runtime.routes.describe_vectorscope.side_effect = describe
        self.observe_appearance(runtime, node)
        selector.default_value = 1.
        runtime.poll()
        capture.assert_not_called()
        runtime.snapshot_scope.assert_not_called()
        self.assertIn(1, runtime.queued)
        selector.default_value = 0.
        runtime.poll()
        capture.assert_called_once()

    def test_direct_read_rechecks_the_route_and_epoch_before_analysis(self):
        runtime, node, executor, route, capture = self.pending_scope()
        self.observe(runtime, node)

        def rewire(*_args, **_options):
            route["source_signature"] = "rewired"
            return capture.return_value

        capture.side_effect = rewire
        runtime.poll()
        self.assertFalse(executor.calls)
        self.assertFalse(runtime.samples)
        self.assertFalse(runtime.scheduler.busy)
        route["source_signature"] = "source"

        def update(*_args, **_options):
            runtime.invalidate(complete=False)
            return capture.return_value

        capture.side_effect = update
        runtime.poll()
        self.assertFalse(executor.calls)
        self.assertFalse(runtime.samples)
        self.assertFalse(runtime.scheduler.busy)
        capture.side_effect = None
        self.observe(runtime, node)
        runtime.poll()
        self.assertEqual(len(executor.calls), 1)

    def test_helper_snapshot_discards_withdrawn_artifact_and_preserves_successor(self):
        runtime, node, executor, _route, capture = self.pending_scope()
        capture.return_value = None
        self.observe(runtime, node)
        original = runtime.demand(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "withdrawn"

            def freeze(_route):
                root.mkdir()
                runtime.release(1)
                self.observe(runtime, node)
                return root, root / "scene.blend", []

            runtime.snapshot_scope.side_effect = freeze
            runtime.poll()
            self.assertFalse(root.exists())
            runtime.create_job.assert_not_called()
            self.assertFalse(executor.calls)
            self.assertFalse(runtime.scheduler.busy)
            successor = runtime.demand(1)
            self.assertGreater(successor.generation, original.generation)
            self.assertEqual(runtime.queued[1].ticket, successor)

    def test_release_during_create_cancels_and_keeps_snapshot_until_retirement(self):
        runtime, node, executor, _route, capture = self.pending_scope()
        capture.return_value = None
        self.observe(runtime, node)
        job = Mock()
        job.retired.return_value = False

        def create(*_args, **_options):
            runtime.release(1)
            return job

        runtime.create_job.side_effect = create
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "retiring"
            root.mkdir()
            runtime.snapshot_scope.return_value = (root, root / "scene.blend", [])
            self.assertTrue(runtime.poll())
            job.cancel.assert_called_once_with()
            self.assertTrue(runtime.poll())
            self.assertTrue(root.exists())
            job.retired.return_value = True
            self.assertFalse(runtime.poll())
            self.assertFalse(root.exists())
            self.assertFalse(executor.calls)
            self.assertFalse(runtime.scheduler.busy)

    def test_capture_and_handoff_each_require_policy_authorization(self):
        runtime, node, executor, _route, capture = self.pending_scope()
        self.observe(runtime, node)
        with patch.object(self.policy, "acquire", return_value=False):
            runtime.poll()
        capture.assert_not_called()
        with patch.object(self.policy, "handoff", return_value=False):
            runtime.poll()
        capture.assert_called_once()
        self.assertFalse(executor.calls)
        self.assertFalse(runtime.scheduler.busy)
        self.assertIn(1, runtime.queued)

    def test_ready_before_gate_does_not_authorize_a_stale_upstream_kernel(self):
        scheduler = self.scheduler()
        ready = Mock(return_value=True)
        runtime, node, executor, _route, capture = self.pending_scope(
            scheduler=scheduler, upstream_ready=ready,
        )
        @contextmanager
        def admission():
            ready.return_value = False
            yield

        gate = Mock()
        gate.commit.side_effect = admission
        runtime.gate = lambda: gate
        self.observe(runtime, node)
        scheduler.advance()
        gate.commit.assert_called_once()
        capture.assert_not_called()
        self.assertFalse(executor.calls)
        self.assertFalse(runtime.scheduler.busy)
        self.assertIn(1, runtime.queued)

    def test_editor_observation_failure_isolates_both_tone_plots(self):
        runtime, node, _executor, _route, _capture = self.pending_scope()
        self.observe_appearance(runtime, node, key=1)
        self.observe_appearance(runtime, node, key=2)
        runtime.observation_failed(1, ReferenceError("unreadable editor"))
        state = runtime.display_state(1, node, frame=self.FRAME, stage="TONE")
        self.assertEqual((state.status, state.appearance_status), ("error", "error"))
        self.assertIn(2, runtime.queued)
        self.assertNotIn(1, runtime.queued)
        self.observe_appearance(runtime, node, key=1)
        self.assertEqual(tuple(runtime.queued), (2, 1))

    def test_unobserved_pixel_invalidation_blocks_publication_and_cache(self):
        runtime, node, executor, _route, capture = self.pending_scope()
        self.observe_appearance(runtime, node)
        runtime.poll()
        executor.complete()
        runtime.invalidate(complete=False)
        runtime.poll()
        self.assertFalse(runtime._input_analyses)
        self.assertFalse(runtime.appearance_plots)
        self.assertFalse(runtime.samples)
        self.assertFalse(runtime.scheduler.busy)
        self.observe_appearance(runtime, node)
        runtime.poll()
        self.assertEqual(capture.call_count, 2)

    def test_mesh_witness_compares_only_on_geometry_updates_and_advances_baseline(self):
        pointer = 37
        watch_type = self.runtime._ScopeWatch
        watch = watch_type(frozenset(), {pointer: "before"}, frozenset(), None, None,
                           False, False, "material", False)
        runtime = self.make_watch_runtime(watch, (pointer,))
        mesh = self.changed_id(pointer, "Mesh", witness="before")
        with patch.object(self.runtime.routes, "vectorscope_mesh_witness",
                          side_effect=lambda value: value.witness):
            self.assertEqual(runtime.invalidate(None, (mesh,)), ())
            self.assertEqual(runtime.source_epochs[1], 1)
            mesh.witness = "after"
            self.assertEqual(runtime.invalidate(None, (mesh,)), (1,))
            self.assertEqual(runtime.watches[1].mesh_witnesses[pointer], "after")
            self.assertEqual(runtime.invalidate(None, (mesh,)), ())
            self.assertEqual(runtime.source_epochs[1], 2)

    def test_compositor_ignores_unrelated_objects_but_keeps_render_layer_dependencies(self):
        watch_type = self.runtime._ScopeWatch
        object_id = self.changed_id(41, "Object")
        without_layers = watch_type(frozenset(), {}, frozenset(), None, None,
                                    False, False, "compositor", False)
        runtime = self.make_watch_runtime(without_layers, (17,))
        self.assertEqual(runtime.invalidate(None, (object_id,)), ())

        with_layers = watch_type(frozenset(), {}, frozenset(), None, None,
                                 False, False, "compositor", True)
        runtime = self.make_watch_runtime(with_layers, (41,))
        self.assertEqual(runtime.invalidate(None, (object_id,)), (1,))

    def test_evaluated_geometry_recaptures_both_tone_plots_even_with_identical_route(self):
        node = self.changed_id(1, "Grade", id_data=self.changed_id(2, "ShaderNodeTree"),
                               pg_use_bake=False, mute=False)
        obj = self.changed_id(3, "Object")
        mesh = self.changed_id(4, "Mesh")
        runtime = self.make_runtime(Mock(), lambda: "Linear Rec.709", create_job=Mock())

        def describe(*_args, dependencies, **_options):
            dependencies.extend((obj, mesh))
            return {"owner_kind": "material", "capture_signature": "unchanged",
                    "source_signature": "source"}

        before = np.array([[[.18, .12, .08, 1.]]], dtype=np.float32)
        after = np.array([[[.03, .08, .91, 1.]]], dtype=np.float32)
        self.enterContext(patch.object(self.runtime.routes, "describe_vectorscope", describe))
        self.enterContext(patch.object(runtime, "_mesh_witness", return_value="base mesh"))
        capture = self.enterContext(patch.object(
            self.runtime, "capture_loaded_image", side_effect=(before, after),
        ))
        tone = self._grade_settings.tone
        self.observe(runtime, node, tone=tone)
        runtime.poll()
        first = self.observe(runtime, node, tone=tone)
        first_ticket = runtime.demand(1)
        self.assertEqual((first.status, first.appearance_status), ("current", "current"))

        # Transform-only notifications still recheck the route and can reuse it.
        self.assertEqual(runtime.invalidate(None, (obj, mesh)), (1,))
        reused = self.observe(runtime, node, tone=tone)
        self.assertIs(reused.appearance, first.appearance)
        self.assertIs(reused.tone_histogram, first.tone_histogram)
        capture.assert_called_once()

        # An evaluated deformation can leave the underlying mesh unchanged.
        revision = runtime.revisions[1]
        self.assertEqual(runtime.invalidate(None, (obj, mesh, obj), geometry_pointers={3}), (1,))
        self.assertEqual(runtime.revisions[1], revision + 1)
        self.assertEqual(runtime.revisions[self.runtime._AppearanceKey(1)], revision + 1)
        stale = runtime.display_state(1, node, frame=self.FRAME, stage="TONE")
        self.assertEqual((stale.status, stale.appearance_status), ("updating", "updating"))
        self.observe(runtime, node, tone=tone)
        self.assertNotEqual(runtime.demand(1).capture_signature, first_ticket.capture_signature)
        runtime.poll()
        refreshed = self.observe(runtime, node, tone=tone)
        self.assertEqual((refreshed.status, refreshed.appearance_status), ("current", "current"))
        self.assertEqual(capture.call_count, 2)
        self.assertIsNot(refreshed.appearance, first.appearance)
        self.assertIsNot(refreshed.tone_histogram, first.tone_histogram)
        self.assertFalse(np.array_equal(refreshed.tone_histogram, first.tone_histogram))

    def test_incomplete_updates_fence_cached_and_running_analysis(self):
        runtime, node, executor, _route, capture = self.pending_scope()
        self.observe(runtime, node)
        runtime.poll()
        first = runtime.demand(1)
        self.assertEqual(runtime.invalidate(None, (), complete=False), (1,))
        self.observe(runtime, node)
        self.assertNotEqual(first.capture_signature, runtime.demand(1).capture_signature)
        executor.complete()
        runtime.poll()
        self.assertEqual(self.observe(runtime, node).status, "updating")
        runtime.poll()
        self.assertEqual(capture.call_count, 2)
        executor.complete()
        runtime.poll()
        self.assertEqual(self.observe(runtime, node).status, "current")

        for invalid in (self.changed_id(0, "Image"), SimpleNamespace()):
            previous = runtime.demand(1)
            self.assertEqual(runtime.invalidate(None, (invalid,)), (1,))
            self.assertEqual(self.observe(runtime, node).status, "updating")
            self.assertNotEqual(previous.capture_signature, runtime.demand(1).capture_signature)

    def test_analysis_reuse_requires_matching_source_and_generation(self):
        runtime, node, executor, _route, _capture = self.pending_scope()
        self.observe(runtime, node)
        runtime.poll()
        completed = executor.complete()
        runtime.poll()
        current = runtime.demand(1)
        self.assertIs(runtime._cached_input_analysis(current), completed)
        self.assertIsNone(runtime._cached_input_analysis(replace(current, source_signature="other")))
        self.assertIsNone(runtime._cached_input_analysis(replace(
            current, source_generation=current.source_generation + 1,
        )))

    def test_unreadable_mesh_cannot_be_its_own_witness(self):
        watch = self.runtime._ScopeWatch(frozenset(), {2: None}, frozenset(), None, None,
                                         False, False, "compositor", True)
        runtime = self.make_watch_runtime(watch, (2,))
        mesh = self.changed_id(2, "Mesh")
        with patch.object(self.runtime.routes, "vectorscope_mesh_witness", side_effect=ReferenceError):
            self.assertEqual(runtime.invalidate(None, (mesh,)), (1,))
            self.assertEqual(runtime.invalidate(None, (mesh,)), (1,))
        self.assertEqual(runtime.source_epochs[1], 3)

    def test_reopened_scope_rejects_prior_receipt_with_equal_signatures(self):
        state = self.policy.initial_state()
        request = self.policy.Event(
            "request", capture_signature="frame one", source_signature="source",
            analysis_signature="analysis", revision=1,
        )
        requested = self.policy.step(state, request)
        generation = requested.state.scope.generation
        active = self.policy.step(requested.state, self.policy.Event(
            "schedule", ticket_generation=generation,
        ))
        released = self.policy.step(active.state, self.policy.Event("release"))
        self.assertTrue(released.effects.clear)
        self.assertTrue(released.effects.cancel)
        self.assertEqual(released.state.scope.active_generation, generation)
        reopened = self.policy.step(released.state, request)
        self.assertNotEqual(reopened.state.scope.source_generation,
                            active.state.scope.source_generation)
        for pending in (released.state, reopened.state):
            with self.subTest(reopened=pending is reopened.state):
                retired = self.policy.step(pending, self.policy.Event(
                    "capture_result", ticket_generation=generation, success=True, revision=1,
                ))
                self.assertFalse(retired.effects.publish)
                self.assertFalse(retired.effects.retain_samples)
                self.assertFalse(retired.state.scheduler.busy)
                self.assertEqual(retired.state.scope.queued, pending is reopened.state)

    def test_unavailable_revision_zero_survives_late_worker_and_allows_retry(self):
        runtime = self.make_runtime(Mock(), Mock(), create_job=Mock())
        request = self.policy.Event(
            "request", capture_signature="image", source_signature="source", revision=0,
        )
        runtime._dispatch(1, request)
        ticket = runtime.demand(1)
        with patch.object(runtime, "_start"):
            runtime._schedule_next()
        unavailable = self.policy.Event("unavailable", revision=0, error="unreadable")
        self.assertTrue(runtime._dispatch(1, unavailable).cancel)
        self.assertIsNone(runtime.demand(1))
        runtime._dispatch_ticket(ticket, "capture_result", success=False, error="late")
        self.assertEqual(runtime._dispatch(1, unavailable), self.policy.Effects())
        failed = runtime._scope_state(1)
        self.assertEqual(self.policy.status(failed, 0, True).error, "unreadable")
        self.assertEqual(self.policy.status(failed, 1, True).status, "updating")
        self.assertTrue(runtime._dispatch(1, request).enqueue)
        self.assertIsNone(runtime._scope_state(1).failure_error)
        self.assertGreater(runtime.demand(1).generation, ticket.generation)

    def test_superseded_failure_is_inert_and_exact_failure_is_visible(self):
        state = self.policy.initial_state()
        first = self.policy.step(state, self.policy.Event(
            "request", capture_signature="frame one", source_signature="source",
            analysis_signature="analysis one", revision=1,
        ))
        first_generation = first.state.scope.generation
        active = self.policy.step(first.state, self.policy.Event(
            "schedule", ticket_generation=first_generation,
        ))
        latest = self.policy.step(active.state, self.policy.Event(
            "request", capture_signature="frame two", source_signature="source",
            analysis_signature="analysis two", revision=2,
        ))
        stale_failure = self.policy.step(latest.state, self.policy.Event(
            "capture_result", ticket_generation=first_generation, revision=1,
            success=False, error="Capture failed",
        ))
        self.assertEqual(
            self.policy.status(stale_failure.state.scope, 2, True).status,
            "updating",
        )
        latest_generation = latest.state.scope.generation
        scheduled = self.policy.step(stale_failure.state, self.policy.Event(
            "schedule", ticket_generation=latest_generation,
        ))
        failure = self.policy.step(scheduled.state, self.policy.Event(
            "capture_result", ticket_generation=latest_generation, revision=2,
            success=False, error="Capture failed",
        ))
        self.assertEqual(
            self.policy.status(failure.state.scope, 2, True).status, "error",
        )

    def test_linear_matrix_moves_density_to_rec709_target(self):
        rgba = np.array([[[1.0, 0.0, 0.0, 1.0]]])
        red_to_blue = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]])
        density = self.analysis.density(rgba, red_to_blue, "Linear Rec.709")
        edges = np.linspace(-self.analysis.CHROMA_LIMIT, self.analysis.CHROMA_LIMIT,
                            self.analysis.SIZE + 1)
        blue_cr = -0.0722 / 1.5748
        expected = tuple(np.searchsorted(edges, coord) - 1 for coord in (blue_cr, 0.5))
        self.assertEqual(tuple(np.argwhere(density > 0)[0]), expected)
        self.assertEqual(density[expected], 1.0)
        self.assertFalse(density.flags.writeable)

    def test_density_weights_alpha_and_excludes_invalid_pixels(self):
        rgba = np.array([[[1, 0, 0, 1.0], [0, 1, 0, 0.25], [0, 0, 1, 0.0],
                          [0, np.nan, 1, 1.0], [1, 1, 0, np.inf]]])
        density = self.analysis.density(rgba, np.eye(3), "Linear Rec.709")
        levels = np.sort(density[density > 0])
        self.assertEqual(len(levels), 2)
        self.assertGreater(levels[1], levels[0])

    def test_raw_histogram_matches_density_sample_bins_and_alpha(self):
        rgba = np.array([[[1, 0, 0, 1.0], [0, 1, 0, 0.25], [0, 0, 1, 0.0],
                          [1, 1, 0, 2.0]]], dtype=np.float32)
        cr, cb, weights, edges = self.analysis.chroma_samples(
            rgba, np.eye(3), "Linear Rec.709", size=16)
        histogram = self.analysis.accumulate(cr, cb, weights, edges)
        brightness = self.analysis.normalize_histogram(histogram)

        self.assertEqual(histogram.shape, (16, 16))
        self.assertAlmostEqual(float(histogram.sum()), 2.25)
        np.testing.assert_array_equal(brightness, self.analysis.density(
            rgba, np.eye(3), "Linear Rec.709", size=16))
        self.assertFalse(brightness.flags.writeable)

    def test_empty_raw_histogram_normalizes_to_zero(self):
        histogram = np.zeros((8, 8), dtype=np.float64)
        brightness = self.analysis.normalize_histogram(histogram)
        np.testing.assert_array_equal(brightness, np.zeros((8, 8), dtype=np.float32))

    def test_appearance_scope_axis_mappings_have_requested_endpoints(self):
        scope = self.appearance_scope
        for peak in self.peaks:
            with self.subTest(peak=peak):
                tone = self.kernel.ToneSettings()
                peak_j = self.tone_scope.peak_j(tone)
                maximum = 100. * self.kernel.prepare_tone(tone).target[-1]
                positions = scope.lightness_position([0., 100., maximum], peak_j)
                np.testing.assert_allclose(positions, [0., .8, 1.], atol=1e-12)
                positions = scope.lightness_position(np.linspace(0., maximum, 1025), peak_j)
                self.assertTrue((np.diff(positions) > 0.).all())
        self.assertEqual(float(scope.saturation_position(0.)), 0.)
        pivot = self.kernel.pg014_spec.SATURATION_PIVOT
        samples = np.array([0., pivot / 2., pivot, pivot * 2., np.inf])
        positions = np.linspace(0., 1., 5)
        np.testing.assert_allclose(scope.saturation_position(samples), positions)
        np.testing.assert_allclose(scope.saturation_value(positions), samples)
        self.assertEqual(float(scope.saturation_position(np.inf)), 1.)
        np.testing.assert_array_equal(scope.saturation_position(np.array([0., np.inf], np.float32)),
                                      [0., 1.])

    def test_saturation_axis_is_reciprocal_and_has_an_algebraic_pointer_inverse(self):
        scope = self.appearance_scope
        pivot = self.kernel.pg014_spec.SATURATION_PIVOT
        raw = pivot * np.geomspace(1.e-7, 1.e7, 401)
        expected = .5 * (1. + (raw - pivot) / np.hypot(raw - pivot, np.sqrt(1.5 * raw * pivot)))
        points = scope.saturation_position(raw)
        self.assertTrue((np.diff(points) > 0.).all())
        np.testing.assert_allclose(points, expected, rtol=0., atol=5.e-16)
        np.testing.assert_allclose(points + points[::-1], 1., rtol=0., atol=2.e-15)
        np.testing.assert_allclose(scope.saturation_value(points), raw, rtol=3.e-9)
        np.testing.assert_array_equal(scope.saturation_value([-1., 2.]), [0., np.inf])

    def test_display_projection_does_not_change_grade_parameters_or_pixels(self):
        scope = self.appearance_scope
        pack = importlib.import_module(self.kernel.__name__ + ".grade_parameters").prepare_parameters
        settings = self.kernel.Settings(appearance=self.kernel.AppearanceSettings(1.7, .4, -2., 2.))
        pixels = np.array([[-.01, .1, .005, .3], [4., .1, .7, 1.], [.01, .015, .02, .5]])
        grade = self.kernel.prepare(settings)
        params, result = pack(grade).pixels, grade.forward_rgb(pixels)
        raw = self.kernel.pg014_spec.SATURATION_PIVOT
        before = scope.saturation_position(raw)
        with patch.object(scope, "SATURATION_PIVOT", 2. * raw):
            self.assertNotEqual(scope.saturation_position(raw), before)
            same = self.kernel.prepare(settings)
            np.testing.assert_array_equal(pack(same).pixels, params)
            np.testing.assert_array_equal(same.forward_rgb(pixels), result)

    def test_appearance_lightness_has_continuous_slope_and_curvature_at_reference(self):
        step = .01
        offsets = step * np.arange(-3, 4)
        for peak in self.peaks:
            with self.subTest(peak=peak):
                peak_j = self.tone_scope.peak_j(self.kernel.ToneSettings())
                left, near_left, before, center, after, near_right, right = (
                    self.appearance_scope.lightness_position(100. + offsets, peak_j)
                )
                slope_left = (3 * center - 4 * before + near_left) / (2 * step)
                slope_right = (-3 * center + 4 * after - near_right) / (2 * step)
                curvature_left = (2 * center - 5 * before + 4 * near_left - left) / step**2
                curvature_right = (2 * center - 5 * after + 4 * near_right - right) / step**2
                self.assertAlmostEqual(slope_left, slope_right, places=8)
                self.assertLess(curvature_left, 0.)
                self.assertAlmostEqual(curvature_left, curvature_right, places=8)

    def test_appearance_scope_clips_samples_above_selected_peak(self):
        scope = self.appearance_scope
        peak_j = 3.0
        maximum = scope.lightness_max(peak_j)
        pixels = np.array([[[maximum + 1., 0., 0., .25], [50., 0., 0., .75],
                            [maximum + 4., 0., 0., 0.], [np.nan, 0., 0., 1.]]])
        result = scope.analyze(pixels, peak_j)
        self.assertEqual(result.peak_j, peak_j)
        self.assertEqual(result.rgba.shape, (144, 288, 4))
        self.assertFalse(result.rgba.flags.writeable)
        np.testing.assert_array_equal(result.rgba, scope.analyze(pixels[:, 1:2], peak_j).rgba)
        self.assertFalse(scope.analyze(pixels[:, :1], peak_j).rgba.any())

    def test_appearance_scope_places_selected_peak_and_infinite_saturation(self):
        scope = self.appearance_scope
        for peak in self.peaks:
            with self.subTest(peak=peak):
                peak_j = self.tone_scope.peak_j(self.kernel.ToneSettings())
                for level, row in ((0., 0), (100., 115), (100. * peak_j, 143)):
                    density = scope.analyze([[[level, 0., 0., 1.]]], peak_j).rgba[..., 3]
                    self.assertEqual(np.unravel_index(np.argmax(density), density.shape), (row, 0))
                captured = np.array([[[100. * peak_j, 0., 0., 1.]]], dtype=np.float32)
                density = scope.analyze(captured, peak_j).rgba[..., 3]
                self.assertEqual(np.unravel_index(np.argmax(density), density.shape), (143, 0))
                captured[..., 0] = np.nextafter(captured[..., 0], np.float32(np.inf))
                self.assertFalse(scope.analyze(captured, peak_j).rgba.any())
                density = scope.analyze([[[0., 20., 0., 1.]]], peak_j).rgba[..., 3]
                self.assertEqual(np.unravel_index(np.argmax(density), density.shape)[1], 287)

    def test_retained_trace_rescales_to_new_peak(self):
        scope = self.appearance_scope
        low, high = (self.kernel.pg014_spec.neutral(nits) / 100.
                     for nits in (500, 4000))
        for old, new in ((low, high), (high, low)):
            with self.subTest(old=old, new=new):
                pixels = [[[50., 0., 0., .5]]]
                original = scope.analyze(pixels, old)
                self.assertIs(scope.rescale(original, old), original)
                retained = scope.rescale(original, new)
                current = scope.analyze(pixels, new)
                self.assertEqual(retained.peak_j, new)
                self.assertFalse(retained.rgba.flags.writeable)
                expected = np.argmax(current.rgba[..., 3].sum(axis=1))
                actual = np.argmax(retained.rgba[..., 3].sum(axis=1))
                self.assertLessEqual(abs(int(actual) - int(expected)), 1)

    def test_appearance_scope_keeps_density_when_opposite_hues_cancel(self):
        scope = self.appearance_scope
        peak_j = 3.0
        opposing = scope.analyze(np.array([[[50., 20., 0., 1.], [50., -20., 0., 1.]]]), peak_j)
        hue = scope.analyze(np.array([[[50., 20., 0., 1.]]]), peak_j)
        occupied = opposing.rgba[..., 3] > 0.
        self.assertTrue(occupied.any())
        np.testing.assert_allclose(opposing.rgba[occupied, :3], .6, atol=1e-6)
        np.testing.assert_array_equal(opposing.rgba[..., 3], hue.rgba[..., 3])
        weighted = scope.analyze(np.array([[[50., 20., 0., 1.], [50., -20., 0., .25]]]), peak_j)
        np.testing.assert_allclose(weighted.rgba[occupied, :3] - .6,
                                   .6 * (hue.rgba[occupied, :3] - .6), atol=1e-6)

    def test_appearance_scope_fades_hue_toward_neutral_and_palette_is_luminance_constant(self):
        scope = self.appearance_scope
        peak_j = 3.0
        chromatic = scope.analyze(np.array([[[50., 8., 0., 1.]]]), peak_j)
        near_gray = scope.analyze(np.array([[[50., .2, 0., 1.]]]), peak_j)
        chromatic_rgb = chromatic.rgba[chromatic.rgba[..., 3] > 0., :3][0]
        neutral_rgb = near_gray.rgba[near_gray.rgba[..., 3] > 0., :3][0]
        self.assertGreater(np.linalg.norm(chromatic_rgb - .6), np.linalg.norm(neutral_rgb - .6))
        np.testing.assert_allclose([chromatic_rgb @ scope._REC709_LUMINANCE,
                                    neutral_rgb @ scope._REC709_LUMINANCE], .6)
        self.assertTrue(np.allclose(scope._RGB_ANCHORS @ scope._REC709_LUMINANCE, .6))

    def test_density_shoulder_lifts_logarithmic_response(self):
        histogram = np.array([[0.0, 1.0, 10.0, 159.0, 830.0]])
        brightness = self.analysis.normalize_histogram(histogram)
        fraction = histogram / histogram.sum()
        log_density = np.log1p(65535.0 * fraction) / np.log1p(65535.0)
        expected = (1.0 - np.exp(-log_density)) / (1.0 - np.exp(-1.0))
        np.testing.assert_allclose(brightness, expected, rtol=0, atol=1e-7)
        self.assertEqual(brightness[0, 0], 0.0)
        np.testing.assert_array_less(log_density[0, 1:], brightness[0, 1:])
        self.assertTrue(np.all(np.diff(brightness[0]) > 0.0))
        self.assertLess(float(brightness[0, -1]), 1.0)
        self.assertFalse(brightness.flags.writeable)

    def test_tone_histogram_uses_neutral_lightness_and_finite_alpha_mass(self):
        defaults = self.kernel.ToneSettings()
        for peak in self.peaks:
            with self.subTest(peak=peak):
                tone = defaults
                # J uses a 100-point scale, while plot coordinates are J / 100.
                ja = 100. * self.tone_scope.peak_j(tone) * .999
                samples = np.array(
                    [[[ja, 0., 0., .25], [ja, 0., 0., 0.], [np.inf, 0., 0., 1.]],
                     [[ja, 0., 0., 1.], [ja, 0., 0., np.nan], [0., 0., 0., 2.]]],
                )
                histogram = self.tone_scope.histogram(samples, tone)
                self.assertEqual(histogram.shape, (128,))
                white_bin = histogram.size - 1
                np.testing.assert_array_equal(np.flatnonzero(histogram), [0, white_bin])
                np.testing.assert_array_equal(histogram[[0, white_bin]], [1., 1.25])
                self.assertFalse(histogram.flags.writeable)

    def test_tone_histogram_tracks_j_independently_of_chroma(self):
        pixels = np.array([[[.07, .03, .015, 1.], [.015, .12, .025, .5]]])
        tone = self.kernel.ToneSettings(input_ev=(1., .5, .25))
        settings = self.kernel.Settings(
            warp=self.kernel.Warp6Settings(
                radial_density=(35., -20., 25., -15., 30., -25.),
            ),
            tone=tone,
            toning=self.kernel.ToningSettings(
                targets=((12., -8.), (-10., 9.), (8., 11.), (-9., -7.), (4., 2.)),
            ),
            appearance=self.kernel.AppearanceSettings(
                saturation_contrast=2.8,
                saturation_stops=.4, shadow_saturation=.5, highlight_saturation=-.75,
            ),
        )
        _rgb, final_appearance = self.kernel.prepare(settings).analyze_rgb(pixels)
        np.testing.assert_array_equal(final_appearance[..., 3], pixels[..., 3])
        lightness = final_appearance[..., 0] / 100.
        visible = lightness <= self.tone_scope.peak_j(tone)
        expected = np.histogram(
            lightness[visible], bins=128, range=(0., self.tone_scope.peak_j(tone)),
            weights=final_appearance[..., 3][visible],
        )[0]
        actual = self.tone_scope.histogram(final_appearance, tone)
        np.testing.assert_array_equal(actual, expected)
        baseline_appearance = self.kernel.prepare(
            self.kernel.Settings(tone=tone),
        ).appearance_rgb(pixels)
        # Density changes J before Tone. Toning and saturation keep that J.
        warped = self.kernel.prepare(self.kernel.Settings(warp=settings.warp, tone=tone)).appearance_rgb(pixels)
        self.assertFalse(np.allclose(final_appearance[..., 0], baseline_appearance[..., 0]))
        self.assertFalse(np.allclose(final_appearance[..., 1:3], baseline_appearance[..., 1:3]))
        np.testing.assert_array_equal(actual, self.tone_scope.histogram(warped, tone))
        exposed = replace(settings, warp=replace(settings.warp, exposure_stops=(1.,) * 6))
        exposed_appearance = self.kernel.prepare(exposed).appearance_rgb(pixels)
        self.assertFalse(np.array_equal(
            actual, self.tone_scope.histogram(exposed_appearance, tone),
        ))

    def test_all_scope_analyses_share_the_final_grade_result(self):
        pixels = np.array([[[.08, .03, .01, 1.], [.2, .1, .04, .25],
                            [.4, .2, .1, 0.]]], dtype=np.float32)
        settings = self.kernel.Settings(
            tone=self.kernel.ToneSettings(midtone_contrast=1),
            appearance=self.kernel.AppearanceSettings(saturation_contrast=1.7),
        )
        final_rgb, appearance = self.kernel.prepare(settings).analyze_rgb(pixels)
        histogram = self.tone_scope.histogram(appearance, settings.tone)
        self.assertEqual(appearance.shape, pixels.shape)
        self.assertTrue(np.all(appearance[..., 3] == pixels[..., 3]))
        trace = self.appearance_scope.analyze(
            appearance, self.tone_scope.peak_j(settings.tone),
        )
        self.assertTrue(trace.rgba[..., 3].any())
        vectorscope = self.analysis.analyze(final_rgb, np.eye(3), settings.space)
        self.assertTrue(vectorscope[..., 3].any())
        self.assertEqual(histogram.shape, (128,))

    def test_output_scope_uses_the_selected_space_controls_and_actual_affected_mask(self):
        pixels = np.array([[[-.2, 1., 1., 1.], [.22, .2, .18, .5],
                            [0., 0., 0., 1.]]], dtype=np.float64)
        for space in ("Linear Rec.709", "Linear Rec.2020", "ACEScg"):
            settings = self.kernel.Settings(space=space)
            for output in (self.kernel.OutputSettings(), self.kernel.OutputSettings(compression_enabled=False),
                           self.kernel.OutputSettings(compression_enabled=False, clip_negative=True),
                           self.kernel.OutputSettings(compression_reach=.8,
                                                      protection=.5, compression_density=-.25)):
                with self.subTest(space=space, output=output):
                    opened = self.kernel.prepare(settings).forward_rgb(pixels)
                    _, mapped, affected = self.kernel.inspect_output_rgb(opened, output, space)
                    self.assertEqual(bool(affected[0, 0]), output.compression_enabled or output.clip_negative)
                    self.assertFalse(affected[0, 1])
                    for inspecting in (False, True):
                        result = self.runtime._analyze_pixels(
                            settings, pixels, output_settings=output,
                            stage="OUTPUT", affected_only=inspecting,
                        ).value.output
                        wanted = self.output_scope.analyze(mapped, space, affected if inspecting else None)
                        np.testing.assert_array_equal(result.rgba, wanted.rgba)
                        self.assertEqual(result.outside, wanted.outside)

    def test_output_scope_mute_is_empty_for_affected_only_and_stack_capture_is_final(self):
        settings = self.kernel.Settings()
        pixels = np.array([[[.3, .1, .05, 1.], [0., 0., 0., .6]]],
                          dtype=np.float64)
        muted = self.runtime._analyze_pixels(
            settings, pixels, final_pixels=True, stage="OUTPUT",
            affected_only=True, muted=True,
        ).value.output
        self.assertFalse(muted.rgba[..., 3].any())

        # A Stack's output selector has already blacked out non-affected pixels.
        stack = self.runtime._analyze_pixels(
            settings, pixels, final_pixels=True, stage="OUTPUT",
            affected_only=True,
        ).value.output
        expected = self.output_scope.analyze(pixels, settings.space)
        np.testing.assert_array_equal(stack.rgba, expected.rgba)

    def test_output_inspection_switches_baked_grade_to_live_input(self):
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree, pg_use_bake=True, mute=False)
        runtime = self.make_runtime(Mock(), lambda: "Linear Rec.709", create_job=Mock())
        observations = []

        def describe(*_args, inspect_output=False, **_kwargs):
            observations.append(inspect_output)
            return {
                "owner_kind": "compositor",
                "capture_signature": "input" if inspect_output else "baked",
                "source_signature": "input" if inspect_output else "baked",
                "capture_output": not inspect_output,
            }

        with patch.object(self.runtime.routes, "describe_vectorscope", side_effect=describe):
            self.observe_output(runtime, node, affected_only=False)
            baked = runtime.demand(1).capture_signature
            self.observe_output(runtime, node, affected_only=True)
            inspected = runtime.demand(1).capture_signature

        self.assertEqual(observations, [False, True])
        self.assertNotEqual(baked, inspected)

    def test_stack_inspection_has_a_distinct_capture_receipt(self):
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "PGCompositorGradeStack", id_data=tree,
                               pg_use_bake=False, mute=False)
        runtime = self.make_runtime(Mock(), lambda: "Linear Rec.709", create_job=Mock())
        route = {"owner_kind": "compositor", "capture_signature": "stack",
                 "source_signature": "stack", "capture_output": True, "stack": True}
        with patch.object(self.runtime.routes, "describe_vectorscope", return_value=route):
            self.observe_output(runtime, node, affected_only=False)
            complete = runtime.demand(1).capture_signature
            self.observe_output(runtime, node, affected_only=True)
            clipped = runtime.demand(1).capture_signature
        self.assertNotEqual(complete, clipped)

    def test_stack_affected_only_does_not_reuse_full_playback_capture(self):
        runtime = self.make_runtime(Mock(), lambda: "Linear Rec.709", create_job=Mock())
        route = {"source_signature": "stack", "scene_key": "scene",
                 "object_key": "object", "view": {}, "stack": True}
        settings = self.kernel.Settings(space="Linear Rec.709")
        runtime.editors[1] = self.runtime._Editor((1, None), self.FRAME, "OUTPUT")
        runtime.payloads[1] = self.runtime._Payload(
            route, settings, 1, final_pixels=True, stage="OUTPUT", affected_only=True,
        )
        runtime._dispatch(1, self.policy.Event(
            "request", capture_signature="stack-clipped", source_signature="source",
            analysis_signature="analysis",
        ))
        pixels = np.ones((1, 1, 4), dtype=np.float32)
        runtime._remember_samples("stack-full", pixels)
        runtime.last_captures[1] = (
            "stack-full", self.runtime._capture_domain(route, settings.space, False),
        )

        runtime.playback_begin(self.FRAME[0])

        self.assertNotIn(1, runtime.playback_inputs)

    def test_toning_shadows_drag_uses_the_model_anchors(self):
        geometry = self.warp_geometry
        point = (0., float(geometry.saturation_position(1.)))
        spec = self.kernel.pg014_spec
        shadow = geometry.center_values(0, point)
        low = geometry.center_values(1, point)
        np.testing.assert_allclose(shadow, (spec.neutral(203. * 2.**-9.5), 0.), atol=1.e-12)
        np.testing.assert_allclose(low, (spec.neutral(203. * 2.**-5.25), 0.), atol=1.e-12)
        self.assertLess(shadow[0], low[0])

    def test_warp_handles_round_trip_at_all_five_toning_destinations(self):
        geometry = self.warp_geometry
        warp = self.kernel.Warp6Settings(radial_density=(30., 20., 0., 0., 0., -40.),
                                          radial_hue_offset=(15., -4., 8., -3., 5., 10.),
                                          midpoint_hue=(20., 10., -10., -40., 60., 50.),
                                          midpoint_density=(.1, .2, .3, -.4, -.2, .3))
        targets = ((4., 2.), (3., 4.), (-2., -3.), (-2., 3.), (.5, 1.))
        toning = self.kernel.ToningSettings(targets=targets)
        web = geometry.web(warp, toning)
        rect = (0., 0., 800., 800.)
        radii = geometry.ring_radii(rect[2], 1.)
        for index, point in enumerate(web.centers):
            np.testing.assert_allclose(geometry.center_values(index, point), targets[index], atol=1.e-12)
            outline = 400. * (1. + point) + [radii[index], 0.]
            self.assertEqual(geometry.handle_at(rect, warp, outline, 1., toning=toning), ("center", index))
        for kind, points in (("radial", web.corners), ("midpoint", web.midpoints)):
            self.assertFalse(points.flags.writeable)
            for index, point in enumerate(points):
                self.assertEqual(geometry.handle_at(rect, warp, 400.*(1.+point), 1.,
                                                    toning=toning), (kind, index))
                self.assertIs(geometry.project_handle(warp, index, point, midpoint=kind=="midpoint"), warp)
        self.assertEqual(web.edges.shape, (6, 2, 2))
        np.testing.assert_array_equal(web.edges[:, 0], web.corners)
        np.testing.assert_array_equal(web.edges[:, 1], np.roll(web.corners, -1, axis=0))
        np.testing.assert_array_equal(web.spokes[:, 0], np.zeros_like(web.midpoints))
        np.testing.assert_array_equal(web.spokes[:, 1], web.midpoints)
        for bad in ((np.nan,1.), (0.,), (1.,np.inf)):
            with self.assertRaises(ValueError):
                geometry.project_handle(warp, 0, bad)

    def test_toning_outlines_scale_together_and_ties_pick_the_smaller_ring(self):
        geometry = self.warp_geometry
        warp, toning = self.kernel.Warp6Settings(), self.kernel.ToningSettings()
        for side, scale, step in ((96., 1., 2.88), (160., 1., 4.8), (340., 1., 6.),
                                  (900., 1., 6.), (680., 2., 12.)):
            rect = (0., 0., side, side)
            radii = geometry.ring_radii(side, scale)
            np.testing.assert_allclose(radii, step * np.arange(5, 0, -1))
            for i, radius in enumerate(radii):
                point = (side * .5 + radius, side * .5)
                self.assertEqual(geometry.handle_at(rect, warp, point, scale, toning=toning), ("center", i))
        rect = (0., 0., 340., 340.)
        for distance, expected in ((0., None), (9., ("center", 4)), (27., ("center", 1)),
                                   (33., ("center", 0)), (33.1, None)):
            hit = geometry.handle_at(rect, warp, (170. + distance, 170.), 1., toning=toning)
            self.assertEqual(hit, expected)

    def test_warp_markers_are_accessible_when_a_toning_outline_crosses_them(self):
        geometry = self.warp_geometry
        warp = self.kernel.Warp6Settings()
        rect = (0., 0., 800., 800.)
        for kind, marker in (("radial", geometry.radial_point(warp, 0)),
                             ("midpoint", geometry.midpoint_point(warp, 0))):
            target = geometry.center_values(0, marker - [30. / 400., 0.])
            toning = self.kernel.ToningSettings(targets=(target,) + ((0., 0.),) * 4)
            point = 400. * (1. + marker)
            self.assertEqual(geometry.handle_at(rect, warp, point, 1., toning=toning), (kind, 0))
            self.assertEqual(geometry.handle_at(rect, warp, point - [60., 0.], 1., toning=toning), ("center", 0))

    def test_midpoint_travel_uses_reset_radius_and_leaves_the_hexagon_fixed(self):
        geometry = self.warp_geometry
        toning = self.kernel.ToningSettings()
        default = self.kernel.Warp6Settings()
        base = replace(default, radial_density=(-95., 150., 40., -70., 35., -12.))
        radius = np.linalg.norm(geometry.radial_point(default, 0))
        original = geometry.web(base, toning)
        np.testing.assert_array_equal(original.midpoints, geometry.web(default, toning).midpoints)
        for density, fraction in ((-1., .25), (-.5, .375), (0., .5), (1., .75)):
            edit = replace(base, midpoint_density=(density,) * 6, midpoint_hue=(45.,) * 6)
            view = geometry.web(edit, toning)
            np.testing.assert_array_equal(view.edges, original.edges)
            np.testing.assert_allclose(np.linalg.norm(view.midpoints, axis=1), fraction * radius)
            for index, point in enumerate(view.midpoints):
                projected = geometry.project_handle(base, index, point, midpoint=True)
                self.assertAlmostEqual(projected.midpoint_density[index], density)
                self.assertAlmostEqual(projected.midpoint_hue[index], 45.)

    def test_midpoint_hue_tracks_both_adjacent_anchors_across_the_seam(self):
        geometry = self.warp_geometry
        base = self.kernel.Warp6Settings(radial_density=(44., -36., 0., 0., 0., 0.),
                                          radial_hue_offset=(10., -10., 0., 0., 0., 0.))
        for index in range(6):
            for density, hue in ((1.,90.),(-1.,-90.),(.35,15.)):
                goal = replace(base, midpoint_density=(density,)*6, midpoint_hue=(hue,)*6)
                point = geometry.midpoint_point(goal,index)
                start = 30. + 60. * index + base.radial_hue_offset[index]
                end = 90. + 60. * index + base.radial_hue_offset[(index + 1) % 6]
                expected = np.radians(start + (end - start) * (.5 + .005 * hue))
                np.testing.assert_allclose(point / np.linalg.norm(point),
                                           (-np.sin(expected), np.cos(expected)), atol=1.e-12)
                projected = geometry.project_handle(base, index, point, midpoint=True)
                np.testing.assert_allclose(geometry.midpoint_point(projected, index), point, atol=1.e-7)
                self.assertEqual(projected.radial_density, base.radial_density)
                self.assertEqual(projected.radial_hue_offset, base.radial_hue_offset)
                self.assertAlmostEqual(projected.midpoint_hue[index], hue)
                self.assertAlmostEqual(projected.midpoint_density[index], density)
                self.assertEqual(sum(bool(v) for v in projected.midpoint_density), 1)

    def test_warp_straight_drags_preserve_hue_and_obey_limits(self):
        warp = self.kernel.Warp6Settings()
        g = self.warp_geometry
        for i in range(6):
            for scale, expected in ((0., -95.), (3., 150.)):
                moved = g.project_handle(warp, i, scale * g.radial_point(warp, i))
                self.assertEqual(moved.radial_hue_offset, warp.radial_hue_offset)
                self.assertEqual(moved.radial_density[i], expected)
                mid = g.project_handle(warp, i, scale * g.midpoint_point(warp, i), midpoint=True)
                self.assertEqual(mid.midpoint_hue, warp.midpoint_hue)
                self.assertEqual(mid.midpoint_density[i], -1. if scale == 0. else 1.)
            moved = g.project_handle(warp, i, g.radial_point(warp, (i+1)%6))
            self.assertLess(moved.radial_hue_offset[i], 60.)
            self.assertGreater(moved.radial_hue_offset[i], 59.)
            self.assertEqual(moved.midpoint_hue, warp.midpoint_hue)

    def test_warp_scope_uses_appearance_projection_tone_ties_and_measured_tint(self):
        size = 65
        anchors = np.asarray(self.warp_scope.TONING_J)
        heights = np.r_[anchors[0], (anchors[1:4]+anchors[:3])*.5] * [1.,-1.,1.,-1.]
        directions = np.array(((0., 1.), (0., -1.), (1., 0.), (-1., 0.)))
        raw_saturation = .35
        ab = raw_saturation * np.abs(heights[:, None]) * directions
        weights = (.125, .25, .5, 1.)
        appearance = np.column_stack((heights, ab, weights))[None]
        colors = np.array(((.2, .4, .8), (.2, .5, .1), (.9, .3, .1), (.6, .2, .6)))
        rgb = self.linear_pixels(colors, weights)[..., :3]
        traces = self.warp_scope.analyze(
            rgb, appearance, "Linear Rec.709", size=size,
        )
        self.assertEqual(len(traces), 6)
        radius = self.appearance_scope.saturation_position(raw_saturation)
        low, high = (int(.5 * size * (1. + offset)) for offset in (-radius, radius))
        center = size // 2
        # Every sample after S lies exactly on a midpoint and belongs to the upper band.
        bins = ((center, low), (center, high), (high, center), (low, center))
        all_pixels = traces[5]
        peak_densities = []
        for trace, peak, color in zip(traces[:4], bins, colors, strict=True):
            self.assertEqual(trace.shape, (size, size, 4))
            self.assertFalse(trace.flags.writeable)
            alpha = trace[..., 3]
            self.assertEqual(np.unravel_index(alpha.argmax(), alpha.shape), peak)
            self.assertEqual(np.count_nonzero(alpha), 7 * 7)
            peak_densities.append(alpha[peak])
            np.testing.assert_allclose(trace[peak][:3], color / color.max(), atol=1.e-6)
            np.testing.assert_array_equal(all_pixels[peak][:3], trace[peak][:3])
        np.testing.assert_allclose(peak_densities, peak_densities[0])
        self.assertTrue(np.all(np.diff([all_pixels[peak][3] for peak in bins]) > 0.))
        self.assertFalse(all_pixels.flags.writeable)

    def test_warp_scope_preserves_zero_lightness_rim_and_excludes_invalid_samples(self):
        size = 33
        cam = np.array([[[0., 1., 0., .5], [0., 0., 0., 1.], [1., 2., 3., 0.],
                         [1., 2., 3., -1.], [1., np.nan, 3., 1.], [1., 2., 3., 1.]]])
        rgb = np.ones((1, 6, 3))
        rgb[0, -1, 2] = np.inf
        args = ("Linear Rec.709",)
        traces = self.warp_scope.analyze(rgb, cam, *args, size=size)
        expected = self.warp_scope.analyze(rgb[:, :2], cam[:, :2], *args, size=size)
        np.testing.assert_array_equal(traces, expected)
        center = size // 2
        self.assertGreater(traces[0][-1, center, 3], 0.)
        self.assertGreater(traces[0][center, center, 3], 0.)
        self.assertFalse(np.any(traces[1:5]))
        np.testing.assert_array_equal(traces[0], traces[5])

    def test_warp_drag_builds_only_requested_rasters_with_identical_pixels(self):
        anchors = np.asarray(self.warp_scope.TONING_J)
        mid = (anchors[:-1] + anchors[1:]) / 2.
        rng = np.random.default_rng(205)
        rgb = rng.uniform(-.1, 2., (17, 11, 3))
        cam = rng.uniform(-1., 1., (17, 11, 4))
        cam[..., 0] *= anchors[-1]
        cam[0, :4, 0] = mid
        cam[0, 4:8, 0] = -mid
        cam[0, :, 3] = .5
        cam[1, 1, 0] = np.nan
        rgb[1, 2, 2] = np.inf
        for pixels in (cam, np.zeros_like(cam)):
            args = rgb, pixels, "Linear Rec.709"
            full = self.warp_scope.analyze(*args)
            for band in (None, 0, 1, 2, 3, 4):
                with patch.object(self.warp_scope, "_trace", wraps=self.warp_scope._trace) as raster:
                    drag = self.warp_scope.Drag(band)
                    preview = self.warp_scope.analyze(*args, drag=drag)
                self.assertEqual(raster.call_count, (1 + (band is not None)) if pixels is cam else 0)
                self.assertTrue(preview.covers(drag))
                self.assertFalse(preview.covers(None))
                self.assertFalse(preview.disk.flags.writeable)
                np.testing.assert_array_equal(preview.disk, full[-1])
                if band is None:
                    self.assertIsNone(preview.ring)
                else:
                    self.assertFalse(preview.ring.flags.writeable)
                    np.testing.assert_array_equal(preview.ring, full[band])

    def warm_warp(self):
        self.now = 0.
        scheduler = self.scheduler(clock=lambda: self.now)
        runtime, node, executor, _route, capture = self.pending_scope(scheduler=scheduler)
        self.observe_warp(runtime, node)
        scheduler.advance()
        full = executor.complete().warp
        self.now += .1
        scheduler.advance()
        self.assertIs(self.observe_warp(runtime, node).warp, full)
        self._grade_settings = replace(
            self._grade_settings, linear=self.kernel.LinearSettings(exposure=1.),
        )
        self.now += .1
        return scheduler, runtime, node, executor, capture, full

    def test_warp_press_preview_release_and_rapid_ring_change(self):
        scheduler, runtime, node, executor, capture, full = self.warm_warp()

        def draw(band=None):
            return runtime.display_state(1, node, frame=self.FRAME, stage="WARP",
                                         held_ring=band, draw_drag=True)

        runtime.observe_editor(1, None, node, frame=self.FRAME, stage="WARP",
                               dragging=True, held_ring=2)
        self.assertIs(draw(2).warp, full)
        scheduler.advance()
        value = executor.complete()
        self.assertIsInstance(value.warp, self.warp_scope.Preview)
        self.assertFalse(value.complete_for("WARP"))
        self.assertTrue(value.complete_for("WARP", self.warp_scope.Drag(2)))
        self.assertEqual(draw(2).status, "preview")
        self.assertIs(draw(2).warp, value.warp)
        self.assertIs(draw(0).warp, full)
        self.assertIs(draw(4).warp, full)
        self.now += .1
        scheduler.advance()
        self.assertEqual(draw(2).status, "updating")
        self.assertIs(draw(2).warp, value.warp)
        self.assertIs(draw(0).warp, full)
        self.assertIsNone(runtime._cached_input_analysis(runtime.demand(1)))
        self.assertFalse(runtime._scope_state(1).published_for_demand)

        released = self.observe_warp(runtime, node)
        self.assertEqual(released.status, "updating")
        self.assertIs(released.warp.disk, value.warp.disk)
        self.assertIs(draw(4).warp, full)
        scheduler.advance()
        final = executor.complete()
        self.now += .1
        scheduler.advance()
        self.assertEqual(draw().status, "current")
        self.assertIs(draw().warp, final.warp)
        self.assertFalse(runtime._warp_previews)
        np.testing.assert_array_equal(final.warp[-1], value.warp.disk)
        np.testing.assert_array_equal(final.warp[2], value.warp.ring)
        capture.assert_called_once()

    def test_warp_release_before_worker_finishes_queues_full_from_same_capture(self):
        scheduler, runtime, node, executor, capture, _full = self.warm_warp()
        runtime.observe_editor(1, None, node, frame=self.FRAME, stage="WARP", dragging=True)
        scheduler.advance()
        ticket = runtime.analysis_active.ticket
        self.observe_warp(runtime, node)
        latest = runtime.demand(1)
        self.assertEqual(latest.capture_signature, ticket.capture_signature)
        self.assertNotEqual(latest.analysis_signature, ticket.analysis_signature)
        partial = executor.complete()
        self.assertIsNone(partial.warp.ring)
        self.now += .1
        scheduler.advance()
        self.assertEqual(runtime.queued[1].ticket, latest)
        self.assertIs(self.observe_warp(runtime, node).warp, partial.warp)
        self.now += .1
        scheduler.advance()
        self.assertTrue(executor.complete().complete_for("WARP"))
        self.now += .1
        scheduler.advance()
        self.assertEqual(self.observe_warp(runtime, node).status, "current")
        capture.assert_called_once()

    def test_warp_replaced_ring_and_playback_never_borrow_a_different_slice(self):
        scheduler, runtime, node, executor, capture, full = self.warm_warp()

        def edit(band):
            runtime.observe_editor(1, None, node, frame=self.FRAME, stage="WARP",
                                   dragging=True, held_ring=band)
            return runtime.display_state(1, node, frame=self.FRAME, stage="WARP",
                                         held_ring=band, draw_drag=True)

        edit(2)
        scheduler.advance()
        first = runtime.analysis_active.ticket
        self.assertIs(edit(0).warp, full)
        self.assertNotEqual(runtime.demand(1).analysis_signature, first.analysis_signature)
        self.assertEqual(executor.complete().warp.drag.band, 2)
        self.now += .1
        scheduler.advance()
        self.assertIs(edit(0).warp, full)
        self.now += .1
        scheduler.advance()
        second = executor.complete().warp
        self.assertEqual(second.drag.band, 0)
        self.assertIs(edit(0).warp, second)
        runtime.playback_begin(self.FRAME[0])
        self.assertIs(edit(0).warp, full)
        self.now += .1
        scheduler.advance()
        self.assertIs(edit(0).warp, full)
        self.now += .1
        scheduler.advance()
        self.assertTrue(executor.complete().complete_for("WARP"))
        self.now += .1
        scheduler.advance()
        self.assertFalse(runtime._warp_previews)
        self.assertEqual(len(edit(0).warp), 6)
        capture.assert_called_once()

    def test_cancelled_warp_cannot_replace_restored_settings_or_another_editor(self):
        scheduler, runtime, node, executor, capture, full = self.warm_warp()
        runtime.observe_editor(1, None, node, frame=self.FRAME, stage="WARP",
                               dragging=True, held_ring=0)
        scheduler.advance()
        self._grade_settings = self.kernel.Settings()
        restored = self.observe_warp(runtime, node)
        self.assertEqual(restored.status, "current")
        self.assertIs(restored.warp, full)
        self.observe_warp(runtime, node, key=2)
        executor.complete()
        self.now += .1
        scheduler.advance()
        self.assertEqual(self.observe_warp(runtime, node).status, "current")
        self.assertIs(self.observe_warp(runtime, node).warp, full)
        self.assertFalse(runtime._warp_previews)
        self.assertIsNone(self.observe_warp(runtime, node, key=2).warp)
        capture.assert_called_once()

    def test_warp_scope_reuses_capture_when_switching_stage_and_refreshes_current(self):
        pixels = np.array([[[.18, .04, .02, 1.], [.02, .1, .4, .5]]],
                          dtype=np.float32)
        tree = self.changed_id(100, "CompositorNodeTree")
        node = self.changed_id(1, "Grade", id_data=tree, pg_use_bake=False)
        route = {"owner_kind": "compositor", "capture_signature": "frame",
                 "source_signature": "source"}
        now = [0.]
        scheduler = self.scheduler(clock=lambda: now[0])
        runtime = self.make_runtime(
            Mock(), lambda: "Linear Rec.709", create_job=Mock(), scheduler=scheduler,
        )
        with (patch.object(self.runtime.routes, "describe_vectorscope",
                           return_value=route),
              patch.object(self.runtime, "capture_loaded_image",
                           return_value=pixels) as capture,
              patch.object(self.warp_scope, "analyze", wraps=self.warp_scope.analyze) as analyze):
            self.observe(runtime, node)
            scheduler.advance()
            self.assertEqual(self.observe(runtime, node).status, "current")
            analyze.assert_not_called()
            pending = self.observe_warp(runtime, node)
            self.assertEqual((pending.status, pending.error), ("updating", None))
            self.assertIsNone(pending.warp)
            now[0] += .1
            scheduler.advance()
            current = self.observe_warp(runtime, node)
            self.assertEqual((current.status, current.error), ("current", None))
            self.assertIsNotNone(current.warp)
            self.assertEqual(len(current.warp), 6)
            self.assertIsNone(current.rgba)
            self.assertIs(self.observe_warp(runtime, node).warp, current.warp)
            self.assertEqual(analyze.call_count, 1)

            self._grade_settings = replace(
                self._grade_settings,
                linear=self.kernel.LinearSettings(exposure=1.),
            )
            runtime.linear_changed(node)
            changed = self.observe_warp(runtime, node)
            self.assertEqual(changed.status, "updating")
            self.assertIs(changed.warp, current.warp)
            now[0] += .1
            scheduler.advance()
            changed = self.observe_warp(runtime, node)
            self.assertEqual(changed.status, "current")
            self.assertEqual(capture.call_count, 1)
            self.assertFalse(np.array_equal(changed.warp, current.warp))
            self.assertEqual(analyze.call_count, 2)

    def test_baked_pixels_are_scoped_without_reapplying_the_grade(self):
        pixels = np.array([[[.08, .03, .01, 1.], [.2, .1, .04, .25]]],
                          dtype=np.float32)
        settings = self.kernel.Settings(
            linear=self.kernel.LinearSettings(exposure=2.),
            warp=self.kernel.Warp6Settings(radial_density=(20., 0., 0., 0., 0., 0.)),
            tone=self.kernel.ToneSettings(midtone_contrast=2, input_ev=(0., 0., 1.)),
            appearance=self.kernel.AppearanceSettings(saturation_contrast=3.),
        )
        linear = self.runtime._analyze_pixels(
            settings, pixels, stage="LINEAR", final_pixels=True,
        ).value
        tone = self.runtime._analyze_pixels(
            settings, pixels, stage="TONE", final_pixels=True,
        ).value
        identity = self.kernel.Settings(
            tone=self.kernel.ToneSettings(input_ev=(0., 0., 1.)),
        )
        expected_appearance = self.kernel.prepare(identity).appearance_from_rgb(pixels)
        np.testing.assert_array_equal(
            linear.vectorscope,
            self.analysis.analyze(pixels, np.eye(3), settings.space),
        )
        np.testing.assert_array_equal(
            tone.appearance.rgba,
            self.appearance_scope.analyze(
                expected_appearance, self.tone_scope.peak_j(settings.tone),
            ).rgba,
        )
        self.assertEqual(tone.appearance.peak_j,
                         self.tone_scope.peak_j(settings.tone))
        graded_rgb, _appearance = self.kernel.prepare(settings).analyze_rgb(pixels)
        self.assertFalse(np.array_equal(
            linear.vectorscope,
            self.analysis.analyze(graded_rgb, np.eye(3), settings.space),
        ))

    @staticmethod
    def linear_pixels(code, alpha):
        code = np.asarray(code, dtype=np.float64)
        magnitude = np.abs(code)
        linear = np.sign(code) * np.where(
            magnitude < 0.081,
            magnitude / 4.5,
            ((magnitude + 0.099) / 1.099) ** (1.0 / 0.45),
        )
        return np.column_stack((linear, alpha))[None]

    def test_trace_normalizes_alpha_weighted_tint_at_equal_chroma(self):
        dark = np.array((0.43, 0.19, 0.25))
        light = dark + 0.4
        pixels = self.linear_pixels([dark, light, light], [1.0, 0.25, 0.0])
        trace = self.analysis.analyze(pixels, np.eye(3), "Linear Rec.709")
        dark_trace = self.analysis.analyze(pixels[:, :1], np.eye(3), "Linear Rec.709")
        visible = trace[..., 3] > 0.0
        self.assertTrue(visible.any())
        weighted = dark + 0.25 * light
        expected = np.broadcast_to(weighted / weighted.max(), trace[visible, :3].shape)
        np.testing.assert_allclose(trace[visible, :3], expected, rtol=1e-6)
        np.testing.assert_allclose(dark_trace[visible, :3],
                                   np.broadcast_to(dark / dark.max(), expected.shape), rtol=1e-6)
        np.testing.assert_array_equal(trace[..., 3], dark_trace[..., 3])
        self.assertEqual(trace.dtype, np.float32)
        self.assertTrue(trace.flags.c_contiguous)
        self.assertFalse(trace.flags.writeable)

    def test_lower_exposure_moves_chroma_without_dimming_the_trace(self):
        pixels = self.linear_pixels([(0.54, 0.19, 0.11)], [0.3])
        peaks = []
        peak_densities = []
        for exposure in (0.0, -8.0):
            matrix = 2.0 ** exposure * np.eye(3)
            trace = self.analysis.analyze(pixels, matrix, "Linear Rec.709")
            density = trace[..., 3]
            peak = np.unravel_index(density.argmax(), density.shape)
            cr, cb, weights, edges = self.analysis.chroma_samples(pixels, matrix, "Linear Rec.709")
            np.testing.assert_array_equal(weights, [0.3])
            self.assertEqual(peak, tuple(np.searchsorted(edges, [cr[0], cb[0]], side="right") - 1))
            self.assertEqual(trace[peak][:3].max(), 1.0)
            peaks.append(peak)
            peak_densities.append(density[peak])
        self.assertNotEqual(*peaks)
        self.assertEqual(*peak_densities)

    def test_trace_shows_occupied_black_and_keeps_empty_bins_transparent(self):
        pixels = self.linear_pixels([(0.0, 0.0, 0.0)], [0.5])
        trace = self.analysis.analyze(pixels, np.eye(3), "Linear Rec.709")
        occupied = trace[..., 3] > 0.0
        self.assertTrue(occupied.any())
        self.assertTrue(np.all(trace[occupied, :3] == 1.0))
        self.assertTrue(np.all(trace[~occupied] == 0.0))

    def test_gaussian_splat_preserves_mass_and_rgb_energy_at_edges(self):
        for size in (1, 2, 16):
            with self.subTest(size=size):
                mass = np.zeros((size, size))
                mass[0, -1] = 2
                energy = mass[..., None] * (0.2, 0.4, 0.8)
                smoothed_mass, smoothed_energy = self.analysis.splat_components(mass, energy)
                self.assertAlmostEqual(smoothed_mass.sum(), mass.sum())
                np.testing.assert_allclose(smoothed_energy.sum(axis=(0, 1)), energy.sum(axis=(0, 1)))
                self.assertEqual(tuple(np.unravel_index(np.argmax(smoothed_mass), mass.shape)),
                                 (0, size - 1))

    def test_gaussian_splat_has_one_bin_sigma_and_compact_support(self):
        mass = np.zeros((16, 16))
        mass[8, 8] = 1.0
        sym, _energy = self.analysis.splat_components(mass, np.zeros((16, 16, 3)))
        self.assertAlmostEqual(sym[9, 8] / sym[8, 8], np.exp(-0.5))
        self.assertAlmostEqual(sym[8, 9] / sym[8, 8], np.exp(-0.5))
        self.assertEqual(np.count_nonzero(sym), 49)

    def test_trace_keeps_measured_chroma_connections(self):
        red, blue = (0.86, 0.12, 0.12), (0.12, 0.12, 0.86)
        endpoints = self.linear_pixels([red, blue], [1.0, 1.0])
        gradient = self.linear_pixels(np.linspace(red, blue, 128), np.ones(128))
        disconnected = self.analysis.analyze(endpoints, np.eye(3), "Linear Rec.709")
        connected = self.analysis.analyze(gradient, np.eye(3), "Linear Rec.709")
        cb, cr = self.analysis.chroma((np.asarray(red) + blue) * 0.5)
        limit = self.analysis.CHROMA_LIMIT
        size = self.analysis.SIZE
        row, column = (int((component + limit) * size / (2.0 * limit))
                       for component in (cr, cb))
        self.assertEqual(disconnected[row, column, 3], 0.0)
        self.assertGreater(connected[row, column, 3], 0.0)
        self.assertEqual(connected[size // 2, size // 2, 3], 0.0)

    def test_trace_uses_signed_coordinates_and_clips_display_rgb(self):
        pixels = self.linear_pixels([(-0.2, 0.1, 0.7), (2.0, 0.0, 0.0)], [0.5, 1.0])
        mass, energy = self.analysis.color_histogram(pixels, np.eye(3), "Linear Rec.709")
        cr, cb, weights, edges = self.analysis.chroma_samples(
            pixels, np.eye(3), "Linear Rec.709")
        self.assertAlmostEqual(mass.sum(), 0.5)
        np.testing.assert_array_equal(mass, self.analysis.accumulate(cr, cb, weights, edges))
        np.testing.assert_allclose(energy.sum(axis=(0, 1)), (0.0, 0.05, 0.35), atol=1e-12)
        expected = ((0.7 - 0.07954) / 1.8556, (-0.2 - 0.07954) / 1.5748)
        np.testing.assert_allclose((cb[0], cr[0]), expected, atol=1e-12)

    def test_trace_is_empty_for_nonfinite_or_transparent_pixels(self):
        pixels = np.array([[[np.nan, 0.7, 0.1, 1.0], [0.1, 0.7, 0.1, 0.0]]])
        trace = self.analysis.analyze(pixels, np.eye(3), "Linear Rec.709", size=8)
        np.testing.assert_array_equal(trace, np.zeros((8, 8, 4), dtype=np.float32))

    def test_guide_targets_are_75_percent_encoded_bars(self):
        positions = {label: (cb, cr) for label, cb, cr in self.analysis.color_bar_targets()}
        self.assertEqual(tuple(positions), ("R", "Y", "G", "C", "B", "M"))
        np.testing.assert_allclose(positions["R"], (-0.15945 / 1.8556, 0.375))
        np.testing.assert_allclose(positions["G"], (-0.5364 / 1.8556, -0.5364 / 1.5748))
        np.testing.assert_allclose(positions["B"], (0.375, -0.05415 / 1.5748))
        for primary, secondary in (("R", "C"), ("G", "M"), ("B", "Y")):
            np.testing.assert_allclose(positions[primary], -np.asarray(positions[secondary]))

    def test_decoded_bars_hit_all_six_boxes_in_every_working_space(self):
        level = ((.75 + .099) / 1.099)**(1. / .45)
        bars = level * np.array(((1., 0., 0.), (1., 1., 0.), (0., 1., 0.),
                                 (0., 1., 1.), (0., 0., 1.), (1., 0., 1.)))
        xyz = bars @ self.kernel.prepare_linear(space="Linear Rec.709").rgb_to_xyz.T
        target = [(cb, cr) for _, cb, cr in self.analysis.color_bar_targets()]
        for space in ("Linear Rec.709", "Linear Rec.2020", "ACEScg"):
            with self.subTest(space=space):
                linear = self.kernel.prepare_linear(space=space)
                pixels = np.column_stack((xyz @ linear.xyz_to_rgb.T, np.ones(len(xyz))))
                cr, cb, _, _ = self.analysis.chroma_samples(pixels[None], linear.rgb_matrix, space)
                np.testing.assert_allclose(np.column_stack((cb, cr)), target, atol=1.e-12, rtol=0.)

    def white_target(self, rgba, settings=None, space="Linear Rec.709"):
        settings = self.kernel.LinearSettings() if settings is None else settings
        prepared = self.kernel.prepare_linear(settings, space)
        return self.analysis.analyze_with_white_target(rgba, prepared.rgb_matrix, space)[1]

    def white_drag_model(self, rgba, settings, space="Linear Rec.709"):
        target = self.white_target(rgba, settings, space)
        return self.white_drag.WhiteDrag.from_target(
            target, self.kernel.Settings(linear=settings, space=space), self.kernel.OutputSettings(),
        )

    def test_white_target_picks_cast_cluster_over_denser_colored_peak(self):
        cast = np.array((1.15, 1.0, 0.75))
        rgba = np.zeros((16, 60, 4))
        # Opaque edges are brightness changes across a cast neutral.
        ramp = 0.36 + 0.12 * (np.indices((16, 12)).sum(axis=0) % 2)
        rgba[:, :12, :3] = ramp[..., None] * cast
        rgba[:, :12, 3] = 1.0
        rgba[:, 13:] = (0.03, 0.45, 0.2, 1.0)
        rgba[:, 12, :3] = (200.0, 0.0, 300.0)

        touching = np.concatenate((rgba[:, :12], rgba[:, 13:]), axis=1)
        for image in (rgba, touching):
            with self.subTest(width=image.shape[1]):
                trace, target = self.analysis.analyze_with_white_target(
                    image, np.eye(3), "Linear Rec.709",
                )
                np.testing.assert_array_equal(trace, self.analysis.analyze(image, np.eye(3), "Linear Rec.709"))
                self.assertIsNotNone(target)
                np.testing.assert_allclose(target.rgb / target.rgb[:, 1:2],
                                           np.broadcast_to(cast, target.rgb.shape), atol=1e-12)

    def test_equal_cast_peaks_use_scope_bin_order(self):
        cast = np.array((1.8, 1.0, 0.45))
        rgba = np.ones((16, 16, 4))
        rgba[:, ::2, :3] = 0.10 * cast
        rgba[:, 1::2, :3] = 0.75 * cast
        # Both peaks have the same illuminant chromaticity and alpha mass.
        # The darker peak comes first in (Cr, Cb) bin order.
        for image in (rgba, rgba[:, ::-1]):
            target = self.white_target(image)
            self.assertIsNotNone(target)
            np.testing.assert_allclose(target.rgb, np.broadcast_to(0.1 * cast, target.rgb.shape))

    def test_white_target_falls_back_to_alpha_weighted_image_mean(self):
        rgba = np.array([[[0.12, 0.18, 0.6, 0.25], [40.0, 0.0, 0.0, 0.0],
                          [0.6, 0.18, 0.12, 0.75]]])
        target = self.white_target(rgba)
        self.assertIsNotNone(target)
        np.testing.assert_allclose(target.weights @ target.rgb,
                                   (0.48, 0.18, 0.24), atol=1e-12)

    def test_gray_world_representatives_cover_periodic_color_stripes(self):
        reds = (0.6, 0.18, 0.12, 1.0)
        blues = (0.12, 0.18, 0.6, 1.0)
        rgba = np.tile((reds, (0, 0, 0, 0), blues, (0, 0, 0, 0)), (32, 32, 1))
        target = self.white_target(rgba)
        self.assertIsNotNone(target)
        np.testing.assert_allclose(target.weights @ target.rgb, (0.36, 0.18, 0.36), atol=0.002)

    def test_white_target_is_bounded_immutable_and_deterministic(self):
        rgba = np.broadcast_to((0.18, 0.18, 0.18, 1.0), (32, 32, 4)).copy()
        first, second = self.white_target(rgba), self.white_target(rgba)
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertLessEqual(len(first.weights), 256)
        self.assertFalse(first.rgb.flags.writeable)
        self.assertFalse(first.weights.flags.writeable)
        self.assertAlmostEqual(first.weights.sum(), 1.0)
        rgba[:] = 0
        np.testing.assert_array_equal(first.rgb, second.rgb)
        np.testing.assert_array_equal(first.weights, second.weights)
        np.testing.assert_allclose(first.rgb, 0.18)

    def test_white_drag_moves_scope_color_in_pointer_direction(self):
        settings = self.kernel.LinearSettings()
        rgba = np.array([[[0.18, 0.18, 0.18, 1.0]]])
        for space in ("Linear Rec.709", "Linear Rec.2020", "ACEScg"):
            drag = self.white_drag_model(rgba, settings, space)
            self.assertIsNotNone(drag)
            for direction in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                with self.subTest(space=space, direction=direction):
                    point = drag.move(settings.source_xy, 10 * direction[0], 10 * direction[1], 200)
                    candidate = replace(settings, source_xy=point)
                    matrix = self.kernel.prepare_linear(candidate, space).rgb_matrix
                    cr, cb, _, _ = self.analysis.chroma_samples(rgba, matrix, space)
                    self.assertGreater(float(np.array((cb[0], cr[0])) @ direction), 0.0)
                    np.testing.assert_allclose(point, self.kernel.project_source_white(point), atol=1e-12)

    def test_white_drag_steers_the_same_output_colors_as_the_plot(self):
        rgba = np.array([[[.22, -.006, .03, .4], [.01, .025, .19, .6]]])
        for space in ("Linear Rec.709", "Linear Rec.2020", "ACEScg"):
            settings = self.kernel.Settings(space=space)
            for output in (self.kernel.OutputSettings(),
                           self.kernel.OutputSettings(compression_enabled=False),
                           self.kernel.OutputSettings(compression_enabled=False, clip_negative=True),
                           self.kernel.OutputSettings(protection=.5, compression_reach=.75,
                                                      compression_density=.4)):
                with self.subTest(space=space, output=output):
                    target = self.runtime._analyze_pixels(
                        settings, rgba, stage="LINEAR", output_settings=output,
                    ).value.white_target
                    drag = self.white_drag.WhiteDrag.from_target(target, settings, output)
                    self.assertIsNotNone(drag)
                    pixels = np.column_stack((target.rgb, np.ones(len(target.weights))))
                    for xy in (settings.linear.source_xy, (.32, .33)):
                        grade = self.kernel.prepare(replace(settings, linear=replace(
                            settings.linear, source_xy=xy,
                        )))
                        final = self.kernel.output_rgb(grade.forward_rgb(pixels), output, space)
                        cb, cr = self.analysis._project(
                            final[:, :3], np.eye(3), self.analysis.linear_to_rec709(space),
                        )
                        expected = target.weights @ np.column_stack((cb, cr))
                        np.testing.assert_allclose(drag._position(xy), expected, atol=1e-12, rtol=0.)

    def test_white_drag_freezes_cohort_and_excludes_isolated_outlier(self):
        space = "Linear Rec.709"
        settings = self.kernel.LinearSettings()
        rgba = np.full((16, 16, 4), 0.18)
        rgba[:, 1::2, :3] = 0.27
        rgba[..., 3] = 1.0
        rgba[0, 0] = (4.0, 0.0, 0.0, 1.0)
        target = self.white_target(rgba)
        self.assertIsNotNone(target)
        np.testing.assert_allclose(target.rgb[:, 0], target.rgb[:, 1])
        np.testing.assert_allclose(target.rgb[:, 1], target.rgb[:, 2])
        drag = self.white_drag.WhiteDrag.from_target(
            target, self.kernel.Settings(linear=settings, space=space), self.kernel.OutputSettings(),
        )
        self.assertIsNotNone(drag)
        expected = drag.move(settings.source_xy, 15, 10, 200)
        self.assertNotEqual(expected, settings.source_xy)
        rgba[:] = 0.0
        np.testing.assert_allclose(drag.move(settings.source_xy, 15, 10, 200), expected, atol=1e-12)

    def test_white_drag_has_no_response_in_empty_black_or_overridden_capture(self):
        space = "Linear Rec.709"
        settings = self.kernel.LinearSettings()
        rgba = np.array([[[0.18, 0.18, 0.18, 1.0]]])
        override = replace(settings, matrix=np.eye(3))
        self.assertIsNone(self.white_drag_model(rgba, override, space))
        for pixel in ((0.18, 0.18, 0.18, 0.0), (0.0, 0.0, 0.0, 1.0),
                      (np.nan, 0.18, 0.18, 1.0), (100.0, 0.0, 0.0, 1.0)):
            with self.subTest(pixel=pixel):
                self.assertIsNone(self.white_drag_model(np.array([[pixel]]), settings, space))

    def test_white_drag_responds_to_color_when_black_dominates_the_plot(self):
        rgba = np.zeros((32, 32, 4), dtype=np.float64)
        rgba[..., 3] = 1.0
        rgba[0, 0] = (1.0, 0.0, 0.0, 1.0)
        settings = self.kernel.LinearSettings()
        drag = self.white_drag_model(rgba, settings)
        self.assertIsNotNone(drag)
        self.assertNotEqual(drag.move(settings.source_xy, 10, 10, 200), settings.source_xy)

    def test_white_drag_keeps_long_moves_in_cat16_domain(self):
        settings = self.kernel.LinearSettings()
        rgba = np.array([[[0.003, 0.003, 0.003, 1.0]]])
        drag = self.white_drag_model(rgba, settings)
        self.assertIsNotNone(drag)
        points = tuple(drag.move(settings.source_xy, 1000 * dx, 1000 * dy, 100)
                       for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)))
        self.assertTrue(any(point != settings.source_xy for point in points))
        for point in points:
            np.testing.assert_allclose(point, self.kernel.project_source_white(point), atol=1e-12)
        self.assertEqual(drag.move(settings.source_xy, np.nan, 1.0, 200), settings.source_xy)
        self.assertEqual(drag.move(settings.source_xy, 1.0, 1.0, 0), settings.source_xy)
