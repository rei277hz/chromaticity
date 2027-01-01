"""Exercise shared work selection, replacement, and cooperative yielding."""

import unittest
from unittest.mock import patch

import color_tools.policy.scheduler as scheduler_policy
import color_tools.runtime.scheduler as scheduler_runtime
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

    def test_observation_failure_only_dispatches_critical_work(self):
        self.scheduler.set_phase("ready")
        self.submit("plot", "plot")
        self.submit("render", "render")
        self.scheduler.advance(observation_failed=True)
        self.assertEqual(self.events, ["render"])
        self.scheduler.advance(observation_failed=True)
        self.assertEqual(self.events, ["render"])
        self.scheduler.advance()
        self.assertEqual(self.events, ["render", "plot"])

    def deny_selection(self):
        original_step = scheduler_runtime.step

        def deny(state, event):
            if event.kind == "select":
                return state, scheduler_policy.Effects()
            return original_step(state, event)

        return patch.object(scheduler_runtime, "step", side_effect=deny)

    def deny_policy_event(self, kind):
        original_step = scheduler_runtime.step

        def deny(state, event):
            if event.kind == kind:
                return state, scheduler_policy.Effects()
            return original_step(state, event)

        return patch.object(scheduler_runtime, "step", side_effect=deny)

    def test_policy_denial_blocks_ordinary_advance(self):
        self.submit("grade", "consistency")

        with self.deny_selection():
            self.scheduler.advance()

        self.assertEqual(self.events, [])
        self.assertTrue(self.scheduler.has("grade"))

    def test_policy_denial_blocks_playback_capture(self):
        self.submit("scope", "plot", playback_capture=True)

        with self.deny_selection():
            dispatched = self.scheduler.dispatch_playback_capture("scope")

        self.assertFalse(dispatched)
        self.assertEqual(self.events, [])
        self.assertTrue(self.scheduler.has("scope"))

    def test_policy_denial_preserves_task_on_withdrawal(self):
        self.submit("grade", "consistency", action=lambda: 1.0, resources=("gpu",),
                    pause_group="preparation")
        self.scheduler.advance()

        with self.deny_policy_event("withdraw"):
            self.scheduler.withdraw("grade")

        self.assertTrue(self.scheduler.has("grade"))
        self.assertEqual(self.scheduler.resources("grade"), ("gpu",))
        self.assertEqual(self.scheduler._group_last["preparation"], "grade")

    def test_denied_settlement_keeps_task_and_resource_ownership(self):
        self.submit("grade", "consistency", resources=("gpu",), pause_group="preparation")
        with self.deny_policy_event("settle"):
            self.scheduler.advance()
        task = self.scheduler._tasks["grade"]
        self.assertIs(self.scheduler._group_owners["preparation"], task)
        self.assertIs(self.scheduler._resource_owners["gpu"], task)
        self.scheduler.advance()
        self.assertFalse(self.scheduler.has("grade"))
        self.assertFalse(self.scheduler._group_owners)
        self.assertFalse(self.scheduler._resource_owners)

    def test_denied_preview_yield_preserves_owner_and_order(self):
        def yield_turn():
            with self.deny_policy_event("yield_preview"):
                self.events.append(self.scheduler.yield_preview_to_waiting_task())
            return .1

        self.submit("first", "consistency", image_preview=True, action=yield_turn,
                    pause_group="preparation")
        self.submit("second", "consistency", image_preview=True)
        first = self.scheduler._tasks["first"]
        serial = first.serial
        self.scheduler.advance()
        self.assertEqual(self.events, [False])
        self.assertIs(self.scheduler._group_owners["preparation"], first)
        self.assertEqual(first.serial, serial)

    def test_empty_selection_never_supplies_a_dispatch_kind(self):
        for event in (
                scheduler_policy.Event("select"),
                scheduler_policy.Event("select", boundary=True),
                scheduler_policy.Event("select", mode="playback_capture"),
                scheduler_policy.Event("select", mode="render")):
            with self.subTest(event=event):
                _, effect = scheduler_policy.step(scheduler_policy.new(), event)
                self.assertEqual(effect, scheduler_policy.Effects())

    def test_withdrawal_policy_removes_old_task_before_reentrant_pause(self):
        def replace_during_pause():
            self.submit("grade", "consistency",
                        action=lambda: self.events.append("replacement"))

        self.submit(
            "grade", "consistency", action=lambda: 1.0,
            resources=("gpu",), on_pause=replace_during_pause,
        )
        self.scheduler.advance()

        self.assertTrue(self.scheduler.withdraw("grade"))
        self.assertTrue(self.scheduler.has("grade"))
        self.scheduler.advance()
        self.assertEqual(self.events, ["replacement"])

    def test_policy_denial_preserves_reserved_resource(self):
        self.submit("grade", "consistency", action=lambda: 1.0, resources=("gpu",))
        self.scheduler.advance()

        with self.deny_policy_event("release"):
            released = self.scheduler.release_resources("grade", ("gpu",))

        self.assertFalse(released)
        self.assertEqual(self.scheduler.resources("grade"), ("gpu",))

    def test_policy_denial_blocks_frame_boundary_service(self):
        self.submit("frame", "frame")
        self.submit("grade", "consistency", image_preview=True)

        with self.deny_selection():
            self.scheduler.service_playback_frame("frame")

        self.assertEqual(self.events, [])
        self.assertTrue(self.scheduler.has("frame"))
        self.assertTrue(self.scheduler.has("grade"))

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

    def test_interactive_cached_plot_alternates_with_preview(self):
        self.submit("grade preview", "consistency", image_preview=True,
                    action=lambda: self.events.append("preview") or .01)
        self.advance(1)
        self.submit("scope", "plot", action=lambda: self.events.append("plot") or .01)

        self.assertTrue(self.scheduler.prioritize_plot("scope"))
        self.advance(1)
        self.now = 0.02
        self.advance(1)
        self.now = 0.04
        self.advance(1)

        self.assertEqual(self.events, ["preview", "plot", "preview", "plot"])

    def test_replacing_drag_work_cannot_starve_a_new_grade_preview(self):
        self.submit("grade", "consistency", image_preview=True,
                    action=lambda: self.events.append("grade") or 0.)
        for tick in range(10):
            self.now = tick * .02
            self.submit("scope", "plot")
            self.scheduler.prioritize_plot("scope")
            self.advance(1)
        self.assertEqual(self.events, ["scope", "grade"] * 5)

    def test_retirement_keeps_gpu_and_allows_cached_refresh_without_spending_preview(self):
        self.submit("retire", "retirement", resources=("gpu",),
                    action=lambda: self.events.append("retire") or .01)
        self.submit("grade", "consistency", image_preview=True,
                    action=lambda: self.events.append("grade") or .01)
        self.submit("scope", "plot", pause_group="capture",
                    collect_plot=lambda: self.events.append("collect"))
        self.scheduler.prioritize_plot("scope")
        self.submit("capture", "plot", resources=("gpu",), playback_capture=True)

        def offer():
            return self.scheduler.dispatch_cached_plot(
                {"scope": 1}, lambda: None, lambda _ticket: self.events.append("start") or .01,
            )

        self.assertTrue(offer())
        self.now += .1
        self.assertFalse(offer())
        self.advance(1)
        self.assertEqual(self.events, ["start", "retire", "grade", "collect"])
        self.assertEqual(self.scheduler._resource_owners["gpu"].key, "retire")
        self.now += .1
        self.assertTrue(offer())
        self.assertEqual(self.scheduler._resource_owners["gpu"].key, "retire")
        self.assertFalse(self.scheduler.dispatch_playback_capture("capture"))

    def test_retirement_shares_only_unreserved_cpu_service(self):
        for options in (dict(resources=("gpu",)), dict(resources=("other",)),
                        dict(prerequisites=("completed",)), dict(playback_capture=True),
                        dict(playback_scope=True), dict(collect_plot=None)):
            with self.subTest(options=options):
                self.scheduler = WorkScheduler(clock=lambda: self.now)
                self.events.clear()
                self.submit("retire", "retirement", resources=("gpu",),
                            action=lambda: self.events.append("retire") or .01)
                self.submit("other", "consistency")
                self.submit("scope", "plot", **{"collect_plot": lambda: None, **options})
                self.advance(1)
                self.assertEqual(self.events, ["retire"])

    def test_final_writer_poll_still_collects_the_offered_plot_before_the_next_edit(self):
        self.submit("retire", "retirement", resources=("gpu",))
        self.submit("grade", "consistency", image_preview=True)
        self.submit("scope", "plot", collect_plot=lambda: self.events.append("collect"))
        self.advance(1)
        self.assertEqual(self.events, ["retire", "grade", "collect"])
        self.assertFalse(self.scheduler.has("retire"))
        self.assertNotIn("gpu", self.scheduler._resource_owners)

    def test_failing_retirement_does_not_share_the_turn(self):
        def fail():
            raise RuntimeError("poll failed")

        self.submit("retire", "retirement", action=fail, resources=("gpu",),
                    on_error=lambda exc: self.events.append(str(exc)))
        self.submit("scope", "plot", collect_plot=lambda: None)
        self.advance(1)
        self.assertEqual(self.events, ["poll failed"])

    def test_retirement_rechecks_live_safety_barriers_and_its_own_submission(self):
        for barrier in ("render", "lifecycle", "frame", "recovering", "replaced", "withdrawn",
                        "failed_observation"):
            with self.subTest(barrier=barrier):
                self.scheduler = WorkScheduler(clock=lambda: self.now)
                self.events.clear()

                def poll():
                    self.events.append("poll")
                    if barrier == "recovering":
                        self.scheduler.set_phase("recovering")
                    elif barrier == "replaced":
                        self.submit("retire", "retirement", resources=("gpu",))
                    elif barrier == "withdrawn":
                        self.scheduler.withdraw("retire")
                    elif barrier != "failed_observation":
                        self.submit("barrier", barrier, ready=lambda: False)
                    return .01

                self.submit("retire", "retirement", action=poll, resources=("gpu",))
                self.submit("scope", "plot", collect_plot=lambda: None)
                self.scheduler.advance(observation_failed=barrier == "failed_observation")
                self.assertEqual(self.events, ["poll"])

    def test_preview_checks_one_plot_without_spending_the_next_dispatch(self):
        def collect():
            self.events.append(("collect", self.scheduler.active))
            self.scheduler.advance()  # Publication can trigger another host callback.

        self.submit("preview", "consistency", image_preview=True,
                    action=lambda: self.events.append("preview") or 0.)
        self.submit("background", "plot", collect_plot=lambda: self.events.append("other"))
        self.submit("scope", "plot", action=lambda: self.events.append("submit") or 0.,
                    collect_plot=collect, pause_group="capture")
        self.scheduler.prioritize_plot("scope")
        self.advance(5)
        self.assertEqual(self.events, [
            "submit", "preview", ("collect", "scope"), "submit", "preview",
            ("collect", "scope"), "submit",
        ])
        self.assertIsNone(self.scheduler.active)

    def test_preview_must_have_a_matching_collection_effect(self):
        self.submit("scope", "plot", collect_plot=lambda: self.events.append("collect"))
        self.submit("preview", "consistency", image_preview=True)
        with self.deny_policy_event("served"):
            self.scheduler.advance()
        self.assertEqual(self.events, ["preview"])
        self.assertTrue(self.scheduler.has("scope"))

    def test_replacing_a_plot_during_preview_cannot_transfer_the_offer(self):
        def preview():
            self.events.append("preview")
            self.submit("scope", "plot", collect_plot=lambda: self.events.append("new"))

        self.submit("scope", "plot", collect_plot=lambda: self.events.append("old"))
        self.submit("preview", "consistency", image_preview=True, action=preview)
        self.advance(2)
        self.assertEqual(self.events, ["preview", "scope"])

    def test_preview_rechecks_recovery_playback_and_higher_work_before_collection(self):
        for change in ("recovering", "closed", "frame", "render", "lifecycle", "playback", "blocked"):
            with self.subTest(change=change):
                self.scheduler = WorkScheduler(clock=lambda: self.now)
                self.events.clear()

                def preview():
                    self.events.append("preview")
                    if change in ("recovering", "closed"):
                        self.scheduler.set_phase(change)
                    elif change == "playback":
                        self.scheduler.mark_playback_scope("scope", True)
                    elif change != "blocked":
                        self.submit(change, change)

                self.submit("scope", "plot", collect_plot=lambda: self.events.append("collect"),
                            ready=lambda: change != "blocked" or not self.events)
                self.submit("preview", "consistency", image_preview=True, action=preview)
                self.scheduler.advance()
                self.assertEqual(self.events, ["preview"])

    def test_plot_collection_never_acquires_resources_or_bypasses_poll_delay(self):
        self.submit("scope", "plot", resources=("gpu",),
                    collect_plot=lambda: self.events.append("gpu"))
        self.submit("preview", "consistency", image_preview=True,
                    action=lambda: self.events.append("preview") or 0.)
        self.scheduler.advance()
        self.assertFalse(self.scheduler._resource_owners)
        self.submit("scope", "plot", action=lambda: .5,
                    collect_plot=lambda: self.events.append("too early"))
        self.scheduler.prioritize_plot("scope")
        self.advance(2)
        self.assertEqual(self.events, ["preview", "preview"])

    def test_completion_failure_backs_off_only_the_plot(self):
        def fail():
            raise RuntimeError("check failed")

        self.submit("scope", "plot", collect_plot=fail,
                    on_error=lambda error: self.events.append(str(error)))
        self.submit("preview", "consistency", image_preview=True)
        self.advance(2)
        self.assertEqual(self.events, ["preview", "check failed"])
        self.now += .2
        self.scheduler.advance()
        self.assertEqual(self.events[-1], "scope")

    def test_failed_preview_leaves_the_plot_for_ordinary_service(self):
        def fail():
            raise RuntimeError("preview failed")

        self.submit("scope", "plot", collect_plot=lambda: self.events.append("collect"))
        self.submit("preview", "consistency", image_preview=True, action=fail,
                    on_error=lambda error: self.events.append(str(error)))
        self.scheduler.advance()
        self.assertEqual(self.events, ["preview failed"])
        self.scheduler.advance()
        self.assertEqual(self.events, ["preview failed", "scope"])

    def test_output_retries_only_share_completed_cached_work(self):
        self.submit("scope", "plot", collect_plot=lambda: self.events.append("collect"))
        self.submit("output", "output_retry",
                    action=lambda: self.events.append("retry") or .02)
        self.scheduler.advance()
        self.assertEqual(self.events, ["retry", "collect"])
        self.now += .03
        with self.deny_policy_event("served"):
            self.scheduler.advance()
        self.assertEqual(self.events, ["retry", "collect", "retry"])
        self.now += .03
        self.submit("scope", "plot", resources=("gpu",),
                    collect_plot=lambda: self.events.append("gpu"))
        self.scheduler.advance()
        self.assertEqual(self.events[-1], "retry")
        self.assertFalse(self.scheduler._resource_owners)

    def test_output_collection_cannot_cross_host_changes(self):
        for change in ("render", "frame", "lifecycle", "recovering", "playback", "replace",
                       "withdraw", "replace_plot", "fail", "observation"):
            with self.subTest(change=change):
                self.scheduler = WorkScheduler(clock=lambda: self.now)
                self.events.clear()

                def retry():
                    self.events.append("retry")
                    if change == "recovering":
                        self.scheduler.set_phase(change)
                    elif change == "playback":
                        self.scheduler.mark_playback_scope("scope", True)
                    elif change == "withdraw":
                        self.scheduler.withdraw("output")
                    elif change == "replace":
                        self.submit("output", "output_retry")
                    elif change == "replace_plot":
                        self.submit("scope", "plot", collect_plot=lambda: self.events.append("new"))
                    elif change == "fail":
                        raise RuntimeError("Output delivery failed")
                    elif change != "observation":
                        self.submit(change, change)

                self.submit("scope", "plot", collect_plot=lambda: self.events.append("collect"))
                self.submit("output", "output_retry", action=retry, on_error=lambda error: None)
                self.scheduler.advance(observation_failed=change == "observation")
                self.assertEqual(self.events, ["retry"])
                if change in ("render", "frame", "lifecycle", "playback", "fail"):
                    self.scheduler.prioritize_plot("scope")
                    self.assertFalse(self.scheduler.dispatch_cached_plot(
                        {"scope": 1}, lambda: None, lambda ticket: self.events.append(ticket) or .01,
                    ))
                    self.assertEqual(self.events, ["retry"])

    def test_cached_dispatch_uses_foreground_and_charges_the_preview_turn(self):
        self.submit("preview", "consistency", image_preview=True,
                    action=lambda: self.events.append("preview") or 0.)
        for key in ("front", "other"):
            self.submit(key, "plot", editor=key, pause_group="capture")
            self.scheduler.prioritize_plot(key)
        self.scheduler.focus("front")
        offers = {"other": 2, "front": 1}

        def start(ticket):
            self.events.append((self.scheduler.active, ticket))
            self.scheduler.prioritize_plot("front", False)
            self.scheduler.advance()
            self.assertFalse(self.scheduler.dispatch_cached_plot(offers, lambda: None, start))
            return .01

        self.assertTrue(self.scheduler.dispatch_cached_plot(offers, lambda: None, start))
        self.assertFalse(self.scheduler.dispatch_cached_plot(offers, lambda: None, start))
        self.advance(1)
        self.assertEqual(self.events, [("front", 1), "preview"])
        self.assertIsNone(self.scheduler.active)

    def test_cached_dispatch_is_only_an_offer_for_the_ordinary_choice(self):
        self.submit("scope", "plot")
        self.scheduler.prioritize_plot("scope")
        self.submit("new", "plot")
        self.scheduler.prioritize_plot("new")
        start = lambda ticket: self.events.append(ticket) or .01
        self.assertFalse(self.scheduler.dispatch_cached_plot({"scope": 1}, lambda: None, start))
        for denied in ("select", "cached_plot"):
            with self.deny_policy_event(denied):
                self.assertFalse(self.scheduler.dispatch_cached_plot({"new": 2}, lambda: None, start))
        self.advance(1)
        self.assertEqual(self.events, ["new"])

    def test_cached_dispatch_preserves_a_preview_turn_even_while_preview_waits(self):
        self.submit("preview", "consistency", image_preview=True,
                    action=lambda: self.events.append("preview") or .1)
        self.advance(1)
        self.submit("scope", "plot")
        self.scheduler.prioritize_plot("scope")

        def start(ticket):
            self.events.append(ticket)
            return .01

        self.assertTrue(self.scheduler.dispatch_cached_plot({"scope": 1}, lambda: None, start))
        self.now += .02
        self.assertFalse(self.scheduler.dispatch_cached_plot({"scope": 2}, lambda: None, start))
        self.now += .1
        self.advance(1)
        self.assertTrue(self.scheduler.dispatch_cached_plot({"scope": 2}, lambda: None, start))
        self.assertEqual(self.events, ["preview", 1, "preview", 2])

    def test_cached_dispatch_rechecks_live_submission_after_host_callbacks(self):
        for change in ("render", "lifecycle", "frame", "withdraw", "replace",
                       "recovering", "closed", "playback", "stopped"):
            with self.subTest(change=change):
                self.scheduler = WorkScheduler(clock=lambda: self.now)

                def ready():
                    if change in ("render", "lifecycle", "frame"):
                        self.submit(change, change)
                    elif change in ("recovering", "closed"):
                        self.scheduler.set_phase(change)
                    elif change == "withdraw":
                        self.scheduler.withdraw("scope")
                    elif change == "replace":
                        self.submit("scope", "plot")
                        self.scheduler.prioritize_plot("scope")
                    elif change == "playback":
                        self.scheduler.mark_playback_scope("scope", True)
                    else:
                        self.scheduler.prioritize_plot("scope", False)
                    return True

                self.submit("scope", "plot", ready=ready)
                self.scheduler.prioritize_plot("scope")
                self.assertFalse(self.scheduler.dispatch_cached_plot(
                    {"scope": 1}, lambda: None, lambda t: self.events.append(t) or .01,
                ))
                self.assertFalse(self.events)

    def test_cached_dispatch_does_not_inherit_replaced_task_or_failed_observation(self):
        self.submit("scope", "plot")
        self.scheduler.prioritize_plot("scope")

        def replace():
            self.submit("scope", "plot")
            self.scheduler.prioritize_plot("scope")

        def fail():
            raise RuntimeError("observation failed")

        start = lambda t: self.events.append(t) or .01
        self.assertFalse(self.scheduler.dispatch_cached_plot({"scope": 1}, replace, start))
        with self.assertLogs(scheduler_runtime.__name__, level="ERROR"):
            self.assertFalse(self.scheduler.dispatch_cached_plot({"scope": 1}, fail, start))
        self.advance(1)
        self.assertEqual(self.events, ["scope"])

    def test_cached_dispatch_cannot_pause_an_owner_or_skip_backoff(self):
        self.submit("owner", "plot", pause_group="capture", action=lambda: 1.,
                    on_pause=lambda: self.events.append("pause"))
        self.advance(1)
        self.submit("scope", "plot", pause_group="capture",
                    on_error=lambda error: self.events.append(str(error)))
        self.scheduler.prioritize_plot("scope")

        def fail(_ticket):
            raise RuntimeError("failed")

        self.assertFalse(self.scheduler.dispatch_cached_plot({"scope": 1}, lambda: None, fail))
        self.assertFalse(self.events)
        self.scheduler.withdraw("owner")
        self.assertFalse(self.scheduler.dispatch_cached_plot({"scope": 1}, lambda: None, fail))
        self.scheduler.wake("scope")
        self.assertFalse(self.scheduler.dispatch_cached_plot({"scope": 1}, lambda: None, fail))
        self.assertEqual(self.events, ["pause", "failed"])
        self.now += .2
        self.advance(1)
        self.assertEqual(self.events[-1], "scope")

    def test_drag_priority_cannot_transfer_to_an_unrelated_capture(self):
        self.submit("grade", "consistency", image_preview=True)
        self.submit("scope", "plot", ready=lambda: False)
        self.assertTrue(self.scheduler.prioritize_plot("scope"))
        self.submit("capture", "plot", playback_capture=True, resources=("gpu",))
        self.assertFalse(self.scheduler.prioritize_plot("capture"))
        self.advance(2)
        self.assertEqual(self.events, ["grade", "capture"])

    def test_interactive_plot_must_wait_for_foreground_capture_ownership(self):
        self.scheduler.focus("foreground")
        self.submit("owner", "plot", pause_group="capture", editor="foreground",
                    action=lambda: self.events.append("owner") or .5)
        self.advance(1)
        self.submit("grade", "consistency", image_preview=True)
        self.submit("scope", "plot", pause_group="capture", editor="background")
        self.scheduler.prioritize_plot("scope")
        self.advance(2)
        self.assertEqual(self.events, ["owner", "grade"])
        self.scheduler.withdraw("owner")
        self.advance(1)
        self.assertEqual(self.events[-1], "scope")

    def test_interactive_plot_only_owes_service_to_an_existing_preview(self):
        self.submit("scope", "plot", action=lambda: 0.)
        self.scheduler.prioritize_plot("scope")
        self.scheduler.advance()
        self.assertEqual(self.scheduler._state, scheduler_policy.new())

        self.submit("grade", "consistency", image_preview=True)
        self.scheduler.advance()
        self.assertEqual(self.scheduler._state.owed, "preview")
        self.assertEqual(self.scheduler._state.preview_key, self.scheduler._tasks["grade"].logical_id)

    def test_interactive_priority_can_be_revoked_before_the_plot_finishes(self):
        self.submit("grade", "consistency", image_preview=True,
                    action=lambda: self.events.append("preview") or .01)
        self.advance(1)
        self.submit("scope", "plot", action=lambda: self.events.append("plot") or .01)
        self.assertTrue(self.scheduler.prioritize_plot("scope"))
        self.advance(1)

        self.scheduler.prioritize_plot("scope", enabled=False)
        self.now = .02
        self.advance(1)

        self.assertEqual(self.events, ["preview", "plot", "preview"])

    def test_unrelated_preview_retyping_preserves_playback_pin(self):
        playing = [False]

        def scope():
            self.events.append("scope")
            playing[0] = True
            return .02

        self.submit("old preview", "consistency", image_preview=True,
                    action=lambda: self.events.append("old preview") or .01)
        self.advance(1)
        self.submit("scope", "plot", action=scope, playback_scope=True,
                    playback_scope_active=lambda: playing[0])
        self.now = .1
        self.advance(1)
        self.submit("new preview", "consistency", image_preview=True,
                    action=lambda: self.events.append("new preview") or .01)
        self.submit("old preview", "consistency",
                    action=lambda: self.events.append("retyped preview"))

        self.now = .12
        self.advance(1)

        self.assertEqual(self.events[-1], "scope")

    def test_disabling_playback_scope_clears_its_pin(self):
        playing = [False]

        def scope():
            self.events.append("scope")
            playing[0] = True
            return .02

        self.submit("scope", "plot", action=scope, playback_scope=True,
                    playback_scope_active=lambda: playing[0])
        self.advance(1)
        self.submit("grade", "consistency", image_preview=True,
                    action=lambda: self.events.append("grade") or .01)
        self.scheduler.mark_playback_scope("scope", False)

        self.advance(1)

        self.assertEqual(self.events[-1], "grade")

    def test_replacing_playback_scope_clears_its_task_instance_pin(self):
        playing = [False]

        def scope():
            self.events.append("scope")
            playing[0] = True
            return .02

        self.submit("scope", "plot", action=scope, playback_scope=True,
                    playback_scope_active=lambda: playing[0])
        self.advance(1)
        self.submit("scope", "plot",
                    action=lambda: self.events.append("replacement scope") or .02,
                    playback_scope=True,
                    playback_scope_active=lambda: playing[0])
        self.submit("grade", "consistency", image_preview=True,
                    action=lambda: self.events.append("grade") or .01)

        self.advance(1)

        self.assertEqual(self.events[-1], "grade")

    def test_same_key_preview_replacement_preserves_its_fair_turn(self):
        def first_preview():
            self.events.append("first preview")
            self.submit(
                "grade", "consistency",
                action=lambda: self.events.append("replacement preview") or .1,
                image_preview=True,
            )
            return .1

        self.submit("grade", "consistency", action=first_preview,
                    image_preview=True)
        self.advance(1)
        self.submit("scope", "plot", action=lambda: self.events.append("plot") or .01)
        self.scheduler.prioritize_plot("scope")

        self.advance(1)
        self.now = .02
        self.advance(1)

        self.assertEqual(
            self.events, ["first preview", "plot", "replacement preview"],
        )

    def test_preview_service_survives_replacement_and_yield_but_not_withdrawal(self):
        def yield_turn():
            self.events.append(self.scheduler.yield_preview_to_waiting_task())
            return .1

        self.submit("first", "consistency", image_preview=True)
        first = self.scheduler._tasks["first"]
        self.submit("first", "consistency", image_preview=True, action=yield_turn)
        replacement = self.scheduler._tasks["first"]
        self.assertNotEqual(first.serial, replacement.serial)
        self.assertEqual(first.logical_id, replacement.logical_id)
        self.submit("other", "consistency", image_preview=True)
        serial = replacement.serial
        self.scheduler.advance()
        self.assertEqual(self.events, [True])
        self.assertGreater(replacement.serial, serial)
        self.assertEqual(first.logical_id, replacement.logical_id)
        self.scheduler.withdraw("first")
        self.submit("first", "consistency", image_preview=True)
        self.assertNotEqual(first.logical_id, self.scheduler._tasks["first"].logical_id)

    def test_preempt_callback_registration_runs_lifecycle_before_drag_plot(self):
        def owner_pause():
            self.events.append("owner paused")
            self.submit("retirement", "lifecycle",
                        action=lambda: self.events.append("retirement"))

        self.submit("owner", "consistency", resources=("gpu",),
                    pause_group="capture", on_pause=owner_pause,
                    action=lambda: self.events.append("owner") or .1)
        self.advance(1)
        self.submit("scope", "plot", resources=("gpu",), pause_group="scope",
                    action=lambda: self.events.append("plot"))
        self.scheduler.prioritize_plot("scope")

        self.advance(1)
        self.assertEqual(self.events, ["owner", "owner paused", "retirement"])
        self.advance(1)
        self.assertEqual(self.events[-1], "plot")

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

    def test_playback_boundary_does_not_dispatch_drag_plot(self):
        self.submit("grade", "consistency", image_preview=True,
                    action=lambda: self.events.append("grade") or .1)
        self.submit("scope", "plot", collect_plot=lambda: self.events.append("collect"))
        self.scheduler.prioritize_plot("scope")
        self.submit("frame", "frame", action=lambda: self.events.append("frame"))

        self.scheduler.service_playback_frame("frame")

        self.assertEqual(self.events, ["frame", "grade"])
        self.assertTrue(self.scheduler.has("scope"))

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
            self.advance(1)
            self.assertEqual(self.events[-1][0], "preview")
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

    def test_retyped_preview_key_does_not_keep_preview_service(self):
        self.submit("grade", "consistency", action=lambda: 0.1,
                    image_preview=True)
        self.advance(1)

        self.submit("grade", "consistency",
                    action=lambda: self.events.append("ordinary grade"))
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

    def test_queued_render_pauses_promoted_owner_instead_of_its_plot(self):
        self.submit("stack", "consistency", action=lambda: 1.,
                    resources=("gpu",), pause_group="stack-preparation",
                    on_pause=lambda: self.events.append("pause stack"))
        self.submit("plot", "plot", prerequisites=("stack",))
        self.advance(1)
        self.submit("render", "render")
        self.advance_after_one_pause()
        self.assertEqual(self.events, ["pause stack", "render"])
        self.assertTrue(self.scheduler.has("plot"))

    def test_two_promoted_prerequisites_pause_the_actual_lane_owner(self):
        self.submit("stack A", "consistency", action=lambda: 1.,
                    pause_group="stack-preparation",
                    on_pause=lambda: self.events.append("pause A"))
        self.submit("stack B", "consistency", pause_group="stack-preparation")
        self.submit("plot", "plot", prerequisites=("stack A", "stack B"))
        self.advance(1)
        self.advance_after_one_pause()
        self.assertEqual(self.events, ["pause A", "stack B"])
        self.assertTrue(self.scheduler.has("stack A"))

    def advance_after_one_pause(self):
        # One selection may pause the owner and a second must make progress.
        choose = self.scheduler._choice

        def bounded_choice(*args, **kwargs):
            self.assertLessEqual(choice.call_count, 2)
            return choose(*args, **kwargs)

        with patch.object(self.scheduler, "_choice", side_effect=bounded_choice) as choice:
            self.scheduler.advance()

    def test_misdirected_pause_effect_cannot_dispatch_over_an_owner(self):
        self.submit("stack", "consistency", action=lambda: 1.,
                    resources=("gpu",), on_pause=lambda: self.events.append("pause"))
        self.submit("plot", "plot", prerequisites=("stack",))
        self.advance(1)
        self.submit("render", "render")
        wrong_id = self.scheduler._tasks["plot"].serial
        with patch.object(scheduler_runtime, "preempt_effect",
                          return_value=scheduler_policy.Effects("pause", wrong_id)):
            self.advance_after_one_pause()
            self.assertFalse(self.scheduler.dispatch_render("render"))
        self.assertEqual(self.events, [])
        self.assertEqual(self.scheduler._resource_owners["gpu"].key, "stack")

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

    def test_close_remains_terminal(self):
        self.submit("plot", "plot")
        self.scheduler.close()

        self.assertEqual(self.scheduler.phase, "closed")
        self.assertFalse(self.scheduler.has_work())
        self.assertIsNone(self.scheduler.advance())
        with self.assertRaises(RuntimeError):
            self.submit("later", "plot")

        self.scheduler.set_phase("ready")
        self.assertEqual(self.scheduler.phase, "closed")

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

    def test_reentrant_pause_failure_reports_both_errors_to_original_owner(self):
        def fail():
            raise RuntimeError("work failed")

        def pause():
            self.events.append("paused")
            self.submit("stack", "consistency", resources=("gpu",))
            raise RuntimeError("pause failed")

        self.submit("stack", "consistency", action=fail, resources=("gpu",),
                    on_pause=pause, on_error=lambda error: self.events.append(str(error)))
        self.advance(2)
        self.assertEqual(self.events, ["paused", "pause failed", "work failed", "stack"])

    def test_backoff_caps_and_only_blocks_frame_service_until_recovery(self):
        def work():
            self.events.append(self.now)
            if len(self.events) != 7:
                raise RuntimeError("retry")
            return 60.

        self.submit("frame", "frame", action=work, on_error=lambda _: None)
        for attempt, delay in enumerate((.2, .4, .8, 1.6, 3.2, 3.2), 1):
            self.assertAlmostEqual(self.scheduler.advance(), delay)
            self.scheduler.wake("frame")
            self.scheduler.service_playback_frame("frame")
            self.assertEqual(len(self.events), attempt)
            self.now += delay + .01
        self.scheduler.wake("frame")
        self.assertAlmostEqual(self.scheduler.advance(), 60.)
        self.scheduler.service_playback_frame("frame")
        self.assertEqual(len(self.events), 8)
        self.assertAlmostEqual(self.scheduler.advance(), 3.2)

