"""Exercise shared work selection, replacement, and cooperative yielding."""

import unittest

from color_tools.runtime.scheduler import WorkScheduler


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.events = []
        self.scheduler = WorkScheduler(clock=lambda: self.now)

    def submit(self, key, kind, *, action=None, **options):
        self.scheduler.submit(key, kind, action or (lambda: self.events.append(key)),
                              **options)

    def advance(self, turns):
        for _ in range(turns):
            self.scheduler.advance()

    def test_foreground_plot_promotes_only_its_transitive_prerequisites(self):
        self.scheduler.focus("main editor")
        self.submit("bake", "bake")
        self.submit("other stack", "consistency")
        self.submit("publication", "consistency", prerequisites=("preparation",))
        self.submit("preparation", "consistency")
        self.submit("foreground plot", "plot", editor="main editor",
                    prerequisites=("publication",), ready=lambda: "publication" in self.events)
        self.submit("other plot", "plot", editor="second editor", prerequisites=("other stack",))
        self.submit("lifecycle", "lifecycle")
        self.submit("render", "render")

        self.assertTrue(self.scheduler.is_promoted("publication"))
        self.assertTrue(self.scheduler.is_promoted("preparation"))
        self.assertFalse(self.scheduler.is_promoted("other stack"))
        self.advance(8)

        self.assertEqual(self.events, [
            "render", "lifecycle", "preparation", "publication", "foreground plot",
            "other stack", "other plot", "bake",
        ])

    def test_newest_plot_per_key_replaces_older_generation(self):
        self.submit("editor", "plot", action=lambda: self.events.append("superseded"))
        self.submit("background", "plot")
        self.submit("editor", "plot", action=lambda: self.events.append("latest"))

        self.advance(2)

        self.assertEqual(self.events, ["latest", "background"])

    def test_interactive_cached_plot_gets_the_next_ordinary_turn(self):
        self.submit("grade preview", "consistency", image_preview=True,
                    action=lambda: self.events.append("preview") or .01)
        self.advance(1)
        self.submit("scope", "plot", action=lambda: self.events.append("plot") or .01)

        self.assertTrue(self.scheduler.prioritize_plot("scope"))
        self.advance(1)
        self.now = 0.02
        self.advance(1)

        self.assertEqual(self.events, ["preview", "plot", "plot"])
        self.assertFalse(self.scheduler._plot_turn_due)

    def test_replacement_updates_reserved_resources(self):
        self.submit("stack", "consistency", resources=("gpu",))
        self.assertEqual(self.scheduler.resources("stack"), ("gpu",))

        self.submit("stack", "consistency", resources=())

        self.assertEqual(self.scheduler.resources("stack"), ())

    def test_playback_boundary_uses_quiescent_window_for_frame_then_grade(self):
        self.submit("scope", "plot")
        self.submit("frame", "frame", action=lambda: self.events.append("frame"))
        self.submit("grade", "consistency", image_preview=True,
                    action=lambda: self.events.append("grade") or 0.1)
        self.scheduler.service_playback_frame("frame")
        self.assertEqual(self.events, ["frame", "grade"])

        # A normal poll is not due yet, but the next frame is a publication window.
        self.submit("frame", "frame")
        self.scheduler.service_playback_frame("frame")
        self.assertEqual(self.events, ["frame", "grade", "frame", "grade"])
        self.submit("render", "render")
        self.scheduler.service_playback_frame("frame")
        self.assertEqual(self.events[-1], "grade")
        self.advance(1)
        self.assertEqual(self.events[-1], "render")

    def test_boundary_cannot_overtake_a_deferred_frame_or_run_other_features(self):
        calls = []
        self.submit("frame", "frame", action=lambda: calls.append("frame") or 0.02)
        self.submit("grade", "consistency", image_preview=True)
        self.submit("scope", "plot")
        self.scheduler.service_playback_frame("frame")
        self.scheduler.service_playback_frame("frame")
        self.assertEqual(calls, ["frame", "frame"])
        self.assertEqual(self.events, [])

    def test_one_shot_capture_requires_ready_existing_plot_without_conflicts(self):
        self.submit("analysis", "plot")
        self.assertFalse(self.scheduler.dispatch_playback_capture("analysis"))
        self.submit("capture", "plot", playback_capture=True, resources=("gpu",))
        self.submit("render", "render")
        self.assertFalse(self.scheduler.dispatch_playback_capture("capture"))
        self.advance(1)
        self.submit("unrelated Grade", "consistency")
        self.assertTrue(self.scheduler.dispatch_playback_capture("capture"))
        self.assertFalse(self.scheduler.dispatch_playback_capture("capture"))
        self.assertEqual(self.events, ["render", "capture"])

    def test_playback_scope_finishes_one_job_then_grade_resumes(self):
        active = [False]
        receipt = [False]

        def scope():
            self.events.append("scope")
            active[0] = not active[0]
            return 0.02

        self.submit("scope", "plot", action=scope, playback_scope=True,
                    playback_scope_active=lambda: active[0])
        self.submit("grade", "consistency", image_preview=True,
                    receipt_ready=lambda: receipt[0],
                    action=lambda: self.events.append("grade") or 0.0)
        self.advance(1)
        self.now = 0.11
        self.advance(1)
        self.submit("frame", "frame")
        self.scheduler.service_playback_frame("frame")
        self.advance(1)
        self.assertEqual(self.events, ["grade", "scope", "frame"])

        receipt[0] = True
        self.scheduler.service_playback_frame("frame")
        self.assertTrue(self.scheduler.playback_analysis_active)
        self.assertEqual(self.events[-1], "grade")
        receipt[0] = False
        self.now = 0.14
        self.advance(2)
        self.assertEqual(
            self.events, ["grade", "scope", "frame", "grade", "scope", "grade"],
        )

    def test_completed_playback_preview_yields_to_another_grade(self):
        def first_grade():
            self.events.append("first")
            self.scheduler.yield_preview_to_waiting_task()
            return 0.01

        self.submit("first", "consistency", action=first_grade,
                    image_preview=True)
        self.submit("second", "consistency", image_preview=True)

        self.advance(2)

        self.assertEqual(self.events, ["first", "second"])

    def test_reentrant_replacement_survives_completion(self):
        def first():
            self.events.append("first")
            self.submit("owner", "consistency", action=lambda: self.events.append("replacement"))

        self.submit("owner", "consistency", action=first)
        self.advance(2)

        self.assertEqual(self.events, ["first", "replacement"])

    def test_running_task_releases_finished_resource_without_losing_priority(self):
        def analyze_pixels():
            self.scheduler.release_resources("scope", ("gpu",))
            return 0.1

        self.submit("scope", "plot", action=analyze_pixels,
                    pause_group="capture", resources=("gpu",))
        key = "scope"
        serial = self.scheduler._tasks[key].serial
        self.scheduler.advance()

        task = self.scheduler._tasks[key]
        self.assertEqual(task.serial, serial)
        self.assertEqual(task.resources, ())
        self.assertNotIn("gpu", self.scheduler._resource_owners)

    def test_dependent_stack_waits_for_every_direct_grade_output(self):
        for key in ("direct A", "direct B"):
            self.submit(key, "consistency")
        self.submit("dependent stack", "consistency",
                    prerequisites=("direct A", "direct B"))
        self.submit("unrelated stack", "consistency")
        self.assertEqual(self.scheduler.prerequisites("dependent stack"),
                         ("direct A", "direct B"))

        self.advance(4)

        self.assertEqual(self.events, [
            "direct A", "direct B", "dependent stack", "unrelated stack",
        ])
        self.assertFalse(self.scheduler.has("dependent stack"))

        self.submit("dependent stack", "consistency", prerequisites=("direct A",))
        self.assertEqual(self.scheduler.prerequisites("dependent stack"), ("direct A",))

    def test_capture_yields_only_to_higher_priority_conflict(self):
        def bake():
            self.events.append("bake")
            return 1.0

        self.submit("bake", "bake", action=bake, pause_group="capture",
                    on_pause=lambda: self.events.append("bake checkpoint"))
        self.advance(1)
        self.submit("unrelated", "consistency")
        self.advance(1)
        self.assertEqual(self.events, ["bake", "unrelated"])

        self.submit("plot", "plot", pause_group="capture")
        self.advance(1)
        self.assertEqual(self.events, ["bake", "unrelated", "bake checkpoint", "plot"])

        self.now = 1.0
        self.advance(1)
        self.assertEqual(self.events[-1], "bake")

    def test_plot_preempts_stack_only_while_owning_shared_gpu_resource(self):
        plot_ready = False

        def stack():
            self.events.append("stack")
            return 0.1

        def plot():
            self.events.append("plot")
            return None if plot_ready else 0.01

        self.submit("stack", "consistency", action=stack,
                    pause_group="stack-preparation", resources=("gpu",),
                    on_pause=lambda: self.events.append("stack yield"))
        self.advance(1)
        self.submit("plot", "plot", action=plot, pause_group="capture",
                    resources=("gpu",))

        self.advance(1)
        self.assertEqual(self.events, ["stack", "stack yield", "plot"])

        plot_ready = True
        self.now = 0.01
        self.advance(1)
        self.assertEqual(self.events[-1], "plot")
        self.assertTrue(self.scheduler.has("stack"))

        self.now = 0.1
        self.advance(1)
        self.assertEqual(self.events[-1], "stack")

    def test_direct_grade_preview_finishes_before_latest_coalesced_plot(self):
        def preview():
            self.events.append("preview")
            return None if self.now >= 0.02 else 0.01

        self.submit("direct grade", "consistency", action=preview,
                    image_preview=True, pause_group="stack-preparation")
        self.advance(1)
        self.submit("scope", "plot", action=lambda: self.events.append("obsolete plot"))
        self.submit("scope", "plot", action=lambda: self.events.append("latest plot"))

        self.now = 0.01
        self.advance(1)
        self.now = 0.02
        self.advance(1)
        self.assertEqual(self.events, ["preview", "preview", "preview"])
        self.assertFalse(self.scheduler.has("direct grade"))

        self.now = 0.03
        self.advance(1)
        self.assertEqual(self.events[-1], "latest plot")
        self.assertNotIn("obsolete plot", self.events)

    def test_preview_window_expires_into_fair_plot_and_preview_turns(self):
        def preview():
            self.events.append(("preview", self.now))
            return 0.01

        def plot():
            self.events.append(("plot", self.now))
            return 0.01

        self.submit("direct grade", "consistency", action=preview,
                    image_preview=True, pause_group="stack-preparation")
        self.advance(1)

        for tick in range(1, 10):
            self.now = tick * 0.011
            self.submit("scope", "plot", action=plot)
            self.assertTrue(
                self.scheduler._is_preview_turn(self.scheduler._tasks["direct grade"]),
                (tick, self.scheduler._preview_turn_deadline,
                 self.scheduler._preview_resume_key, self.scheduler._plot_turn_due),
            )
            choice = self.scheduler._choice(self.now)[0]
            self.assertEqual(
                None if choice is None else choice.key, "direct grade",
                (tick, self.scheduler._plot_turn_due, self.scheduler.pending()),
            )
            self.advance(1)
            self.assertEqual(
                self.events[-1][0], "preview",
                (tick, self.events, self.scheduler._preview_turn_key,
                 self.scheduler._preview_turn_deadline,
                 self.scheduler._plot_turn_due),
            )
        self.assertEqual(len(self.events), 10)
        self.assertTrue(all(event[0] == "preview" for event in self.events))

        self.now = 0.1
        self.advance(1)
        self.assertEqual(self.events[-1][0], "plot")
        self.now = 0.11
        self.advance(1)
        self.assertEqual(self.events[-1][0], "preview")
        self.now = 0.12
        self.advance(1)
        self.assertEqual(self.events[-1][0], "plot")

    def test_direct_grade_preview_yields_active_stack_work(self):
        self.submit("stack", "consistency", action=lambda: 0.1,
                    pause_group="stack-preparation", resources=("gpu",),
                    on_pause=lambda: self.events.append("stack yielded"))
        self.advance(1)
        self.submit("direct grade", "consistency",
                    action=lambda: self.events.append("direct preview"),
                    image_preview=True, pause_group="stack-preparation")

        self.advance(1)

        self.assertEqual(self.events, ["stack yielded", "direct preview"])

    def test_render_can_preempt_protected_grade_preview(self):
        self.submit("direct grade", "consistency", action=lambda: 0.1,
                    image_preview=True, pause_group="stack-preparation")
        self.advance(1)
        self.submit("render", "render", action=lambda: self.events.append("render"))

        self.advance(1)

        self.assertEqual(self.events, ["render"])

    def test_image_preview_flag_is_limited_to_consistency_tasks(self):
        with self.assertRaisesRegex(ValueError, "consistency task"):
            self.submit("invalid", "plot", image_preview=True)

    def test_preview_turn_is_cleared_when_key_becomes_ordinary_work(self):
        self.submit("grade", "consistency", action=lambda: 0.1,
                    image_preview=True)
        self.advance(1)
        self.assertEqual(self.scheduler._preview_turn_key, "grade")

        self.submit("grade", "consistency")
        self.assertIsNone(self.scheduler._preview_turn_key)
        self.submit("new preview", "consistency", image_preview=True,
                    action=lambda: self.events.append("new preview"))

        self.advance(1)

        self.assertEqual(self.events, ["new preview"])

    def test_promoted_preparation_keeps_shared_slot_between_polls(self):
        def background():
            self.events.append("background")
            return 0.0

        def prerequisite():
            self.events.append("prerequisite")
            return 0.02 if self.now == 0.0 else None

        self.submit("background", "consistency", action=background,
                    pause_group="stack-preparation")
        self.advance(1)
        self.submit("prerequisite", "consistency", action=prerequisite,
                    pause_group="stack-preparation")
        self.submit("plot", "plot", prerequisites=("prerequisite",))
        self.advance(2)
        self.assertEqual(self.events, ["background", "prerequisite"])
        self.assertTrue(self.scheduler.is_promoted("prerequisite"))

        self.now = 0.02
        self.advance(3)
        self.assertEqual(self.events, ["background", "prerequisite", "prerequisite",
                                       "plot", "background"])
        self.assertFalse(self.scheduler.is_promoted("prerequisite"))

    def test_equal_priority_stack_preparations_take_turns(self):
        self.submit("stack A", "consistency", pause_group="stack-preparation",
                    action=lambda: self.events.append("stack A"))
        self.submit("stack B", "consistency", pause_group="stack-preparation",
                    action=lambda: self.events.append("stack B"))
        self.submit("plot", "plot", prerequisites=("stack A", "stack B"),
                    ready=lambda: False)

        self.advance(2)

        self.assertEqual(self.events, ["stack A", "stack B"])

    def test_preview_releases_promotion_but_not_exact_plot_dependency(self):
        preview_ready = False
        full_ready = False

        def prepare():
            self.events.append("full" if full_ready else "preview")
            return None if full_ready else 0.0

        self.submit("stack", "consistency", pause_group="stack-preparation",
                    action=prepare, promotion_satisfied=lambda: preview_ready)
        self.submit("plot", "plot", prerequisites=("stack",),
                    ready=lambda: full_ready)

        self.advance(1)
        self.assertTrue(self.scheduler.is_promoted("stack"))
        preview_ready = True
        self.assertFalse(self.scheduler.is_promoted("stack"))

        self.advance(1)
        self.assertEqual(self.events, ["preview", "preview"])
        self.assertTrue(self.scheduler.has("stack"))

        full_ready = True
        self.advance(2)
        self.assertEqual(self.events, ["preview", "preview", "full", "plot"])

    def test_recovery_discards_preload_work_then_reopens_plots(self):
        self.submit("old plot", "plot")
        self.submit("old stack", "consistency")
        self.submit("old bake", "bake")
        self.scheduler.set_phase("changing")
        self.scheduler.discard_ordinary()
        self.submit("new plot", "plot")
        self.submit("recovery", "lifecycle")
        self.submit("render", "render")
        self.assertIsNone(self.scheduler.advance())

        self.scheduler.set_phase("recovering")
        self.advance(3)
        self.assertEqual(self.events, ["render", "recovery"])

        self.scheduler.set_phase("ready")
        self.advance(1)
        self.assertEqual(self.events, ["render", "recovery", "new plot"])

    def test_startup_admits_consistency_while_fencing_plots_and_bake(self):
        self.scheduler.set_phase("starting")
        self.submit("startup", "lifecycle", action=lambda: self.events.append("startup"),
                    ready=lambda: "grade" in self.events)
        self.submit("grade", "consistency")
        self.submit("plot", "plot")
        self.submit("bake", "bake")

        self.advance(2)
        self.assertEqual(self.events, ["grade", "startup"])
        self.assertNotIn("plot", self.events)
        self.assertNotIn("bake", self.events)
        self.assertTrue(self.scheduler.has("plot"))
        self.assertTrue(self.scheduler.has("bake"))

        self.scheduler.set_phase("ready")
        self.advance(3)
        self.assertEqual(self.events, ["grade", "startup", "plot", "bake"])

    def test_failure_reports_to_owner_then_waits_for_backoff(self):
        def fail():
            raise RuntimeError("broken receipt")

        self.submit("stack", "consistency", action=fail,
                    on_error=lambda error: self.events.append(str(error)))
        self.assertEqual(self.scheduler.advance(), 0.2)
        self.submit("unrelated", "consistency")
        self.scheduler.wake("stack")
        self.advance(2)
        self.assertEqual(self.events, ["broken receipt", "unrelated"])

        self.now = 0.2
        self.advance(1)
        self.assertEqual(self.events, ["broken receipt", "unrelated", "broken receipt"])

