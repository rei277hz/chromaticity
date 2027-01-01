import unittest

from color_tools.features.grade.policy.node import (
    Effects,
    Event,
    effective_bake,
    inspection_action,
    new,
    output_allowed,
    output_mode,
    selection_verified,
    step,
)


class KernelReadinessTests(unittest.TestCase):
    def test_presentation_refresh_preserves_logical_readiness_and_requests_no_work(self):
        for state in (new(), new("grade-a"), new("grade-a", "grade-a"),
                      new("grade-b", "grade-a"), new("grade-a", error="failed")):
            updated, effects = step(state, Event("presentation"))
            self.assertEqual(updated, state)
            self.assertEqual(effects, Effects(output_mode=output_mode(state), error=state.error))

    def transition(self, state, kind, signature=None, error=None, quality="full",
                   preparation_signature=None, playback_preview=False):
        if kind == "preparation_result" and error is not None \
                and preparation_signature is None:
            preparation_signature = signature
        updated, effects = step(
            state,
            Event(
                kind, signature, error, quality,
                preparation_signature=preparation_signature, playback_preview=playback_preview,
            ),
        )
        self.assertEqual(effects.output_mode, output_mode(updated))
        self.assertEqual(effects.error, updated.error)
        self.assertEqual(effects.output_mode == "current", output_allowed(updated))
        return updated, effects

    def installed(self, signature="grade-a", quality="full"):
        state, _ = self.transition(new(), "request", signature)
        state, _ = self.transition(state, "preparation_result", signature, quality=quality)
        state, _ = self.transition(state, "installation_result", signature, quality=quality)
        return state

    def test_full_quality_preparation_and_installation_are_distinct(self):
        state = new()
        self.assertIsNone(state.desired_signature)
        self.assertIsNone(state.applied_signature)
        self.assertIsNone(state.applied_quality)
        self.assertFalse(state.gesture_active)

        state, effects = self.transition(state, "request", "grade-a")
        self.assertEqual(effects.output_mode, "pending")
        self.assertEqual((effects.action, effects.signature), ("prepare", "grade-a"))
        state, effects = self.transition(state, "preparation_result", "grade-a")
        self.assertEqual((effects.action, effects.signature), ("build", "grade-a"))
        self.assertEqual(effects.quality, "full")
        self.assertIsNone(state.applied_signature)
        state, effects = self.transition(state, "installation_result", "grade-a")
        self.assertEqual(effects.output_mode, "current")
        self.assertEqual(state.applied_signature, "grade-a")
        self.assertEqual(state.applied_quality, "full")

    def test_last_good_result_stays_visible_after_release(self):
        state, _ = self.transition(self.installed(), "gesture_begin")
        self.assertTrue(state.gesture_active)
        state, effects = self.transition(state, "request", "grade-b")
        self.assertEqual(state.applied_signature, "grade-a")
        self.assertEqual(effects.output_mode, "preview")

        state, effects = self.transition(state, "gesture_release")
        self.assertFalse(state.gesture_active)
        self.assertEqual(state.applied_signature, "grade-a")
        self.assertEqual(state.applied_quality, "full")
        self.assertEqual(effects.output_mode, "preview")
        self.assertFalse(output_allowed(state))

    def test_first_request_without_last_good_is_pending_not_error(self):
        state, effects = self.transition(new(), "request", "grade-a")
        self.assertEqual(effects.output_mode, "pending")
        self.assertIsNone(effects.error)
        self.assertIsNone(state.applied_signature)

    def test_matching_33_preview_survives_release_until_full_install(self):
        state, effects = self.transition(new(), "request", "grade-b")
        self.assertEqual((effects.action, effects.signature), ("prepare", "grade-b"))
        state, effects = self.transition(
            state, "preparation_result", "grade-b", quality="preview"
        )
        self.assertEqual((effects.action, effects.signature), ("build", "grade-b"))
        self.assertEqual(effects.quality, "preview")
        state, effects = self.transition(
            state, "installation_result", "grade-b", quality="preview"
        )
        self.assertEqual(state.applied_signature, "grade-b")
        self.assertEqual(state.applied_quality, "preview")
        self.assertEqual(effects.output_mode, "preview")
        self.assertFalse(output_allowed(state))

        state, effects = self.transition(state, "gesture_release")
        self.assertEqual(state.applied_signature, "grade-b")
        self.assertEqual(state.applied_quality, "preview")
        self.assertEqual(effects.output_mode, "preview")

        state, effects = self.transition(state, "preparation_result", "grade-b")
        self.assertEqual(effects.quality, "full")
        state, effects = self.transition(state, "installation_result", "grade-b")
        self.assertEqual(state.applied_quality, "full")
        self.assertEqual(effects.output_mode, "current")

    def test_superseded_33_preview_is_accepted_only_during_gesture(self):
        state, _ = self.transition(new(), "request", "grade-a")
        state, _ = self.transition(state, "gesture_begin")
        state, _ = self.transition(state, "request", "grade-b")
        state, effects = self.transition(
            state, "preparation_result", "grade-a", quality="preview"
        )
        self.assertEqual((effects.action, effects.signature), ("build", "grade-a"))
        self.assertEqual(effects.quality, "preview")
        state, effects = self.transition(
            state, "installation_result", "grade-a", quality="preview"
        )
        self.assertEqual(state.applied_signature, "grade-a")
        self.assertEqual(effects.output_mode, "preview")

        state, effects = self.transition(state, "gesture_release")
        self.assertEqual(state.applied_signature, "grade-a")
        self.assertEqual(effects.output_mode, "preview")
        unchanged, effects = self.transition(
            state, "installation_result", "grade-a", quality="preview"
        )
        self.assertEqual(unchanged, state)
        self.assertEqual(effects.output_mode, "preview")
        self.assertNotEqual(effects.action, "build")

    def test_superseded_full_result_updates_preview_during_gesture(self):
        state, _ = self.transition(new(), "request", "grade-a")
        state, _ = self.transition(state, "gesture_begin")
        state, _ = self.transition(state, "request", "grade-b")
        state, effects = self.transition(state, "preparation_result", "grade-a")
        self.assertEqual((effects.action, effects.signature), ("build", "grade-a"))
        self.assertEqual(effects.quality, "full")
        state, effects = self.transition(state, "installation_result", "grade-a")
        self.assertEqual(state.applied_signature, "grade-a")
        self.assertEqual(state.applied_quality, "full")
        self.assertEqual(effects.output_mode, "preview")
        self.assertFalse(output_allowed(state))

        state, effects = self.transition(state, "gesture_release")
        self.assertEqual(state.applied_signature, "grade-a")
        self.assertEqual(effects.output_mode, "preview")

    def test_late_preview_does_not_replace_full_result_for_same_signature(self):
        state = self.installed("grade-a")
        state, _ = self.transition(state, "gesture_begin")
        state, effects = self.transition(
            state, "preparation_result", "grade-a", quality="preview"
        )
        self.assertEqual(state.applied_quality, "full")
        self.assertNotEqual(effects.action, "build")
        state, effects = self.transition(
            state, "installation_result", "grade-a", quality="preview"
        )
        self.assertEqual(state.applied_quality, "full")
        self.assertEqual(effects.output_mode, "current")

    def test_lagging_playback_install_requires_authorization_on_each_receipt(self):
        state, _ = self.transition(self.installed("first"), "request", "latest")
        state, effects = self.transition(
            state, "preparation_result", "intermediate", playback_preview=True)
        self.assertEqual((effects.action, effects.signature), ("build", "intermediate"))
        self.assertEqual(effects.quality, "full")
        self.assertEqual(state.applied_signature, "first")
        stopped, _ = self.transition(state, "installation_result", "intermediate")
        self.assertEqual(stopped, state)

        state, effects = self.transition(
            state, "installation_result", "intermediate", playback_preview=True)
        self.assertEqual(state.applied_signature, "intermediate")
        self.assertEqual(state.desired_signature, "latest")
        self.assertFalse(state.gesture_active)
        self.assertEqual(effects.output_mode, "preview")
        state, effects = self.transition(state, "installation_result", "latest")
        self.assertTrue(output_allowed(state))

    def test_lagging_playback_cannot_replace_current_or_failed_output_or_install_partial(self):
        for state, quality in ((self.installed("latest"), "full"),
                               (new("latest", error="failed"), "full"),
                               (new("latest"), "preview")):
            for kind in ("preparation_result", "installation_result"):
                with self.subTest(state=state, quality=quality, kind=kind):
                    unchanged, effects = self.transition(
                        state, kind, "earlier", quality=quality, playback_preview=True)
                    self.assertEqual(unchanged, state)
                    self.assertNotEqual(effects.action, "build")

    def test_preview_failure_clears_applied_output_and_waits_for_retry(self):
        state = self.installed("grade-b", quality="preview")
        failed, effects = self.transition(
            state, "preparation_result", "grade-b", "65-cube failure"
        )
        self.assertIsNone(failed.applied_signature)
        self.assertIsNone(failed.applied_quality)
        self.assertEqual(failed.error, "65-cube failure")
        self.assertEqual(effects.output_mode, "error")

        unchanged, effects = self.transition(failed, "installation_result", "grade-b")
        self.assertEqual(unchanged, failed)
        self.assertEqual(effects.output_mode, "error")
        retried, effects = self.transition(failed, "request", "grade-b")
        self.assertEqual(retried.error, failed.error)
        self.assertEqual((effects.action, effects.signature), ("prepare", "grade-b"))
        prepared, effects = self.transition(retried, "preparation_result", "grade-b")
        self.assertEqual(prepared, retried)
        self.assertEqual((effects.action, effects.signature), ("build", "grade-b"))
        self.assertEqual(effects.output_mode, "error")

    def test_only_current_full_recovery_receipt_clears_a_failed_output(self):
        failed, _ = self.transition(
            self.installed("grade-a"), "installation_result", None,
            "bank repair failed",
        )
        stale, effects = self.transition(failed, "recovery_result", "grade-b")
        self.assertEqual(stale, failed)
        self.assertEqual(effects.output_mode, "error")
        preview, effects = self.transition(
            failed, "recovery_result", "grade-a", quality="preview"
        )
        self.assertEqual(preview, failed)
        self.assertEqual(effects.output_mode, "error")
        recovered, effects = self.transition(failed, "recovery_result", "grade-a")
        self.assertTrue(output_allowed(recovered))
        self.assertEqual(effects.output_mode, "current")

    def test_new_demand_outside_gesture_retains_last_good_result(self):
        state, effects = self.transition(self.installed(), "request", "grade-b")
        self.assertEqual(state.applied_signature, "grade-a")
        self.assertEqual(state.applied_quality, "full")
        self.assertEqual(effects.output_mode, "preview")
        self.assertEqual((effects.action, effects.signature), ("prepare", "grade-b"))
        self.assertFalse(output_allowed(state))

    def test_request_tracks_preparation_correlation(self):
        state = new()
        state, effects = self.transition(
            state,
            "request",
            "kernel-a",
            preparation_signature="preparation-a",
        )
        self.assertEqual(state.desired_preparation_signature, "preparation-a")
        self.assertEqual((effects.action, effects.signature), ("prepare", "preparation-a"))

    def test_only_failure_for_current_preparation_demand_sets_error(self):
        state, _ = self.transition(
            new(), "request", "kernel-a", preparation_signature="preparation-a"
        )
        state, _ = self.transition(
            state, "request", "kernel-b", preparation_signature="preparation-b"
        )
        unchanged, effects = self.transition(
            state,
            "preparation_result",
            error="late failure",
            preparation_signature="preparation-a",
        )
        self.assertEqual(unchanged, state)
        self.assertEqual(effects.output_mode, "pending")

        failed, effects = self.transition(
            unchanged,
            "preparation_result",
            error="current failure",
            preparation_signature="preparation-b",
        )
        self.assertEqual(failed.error, "current failure")
        self.assertEqual(effects.output_mode, "error")

    def test_stale_result_after_release_does_not_replace_last_good(self):
        state, _ = self.transition(self.installed("grade-a"), "gesture_begin")
        state, _ = self.transition(state, "request", "grade-b")
        state, effects = self.transition(state, "gesture_release")
        self.assertEqual(state.applied_signature, "grade-a")
        self.assertEqual(effects.output_mode, "preview")

        unchanged, effects = self.transition(
            state, "installation_result", "older-intermediate"
        )
        self.assertEqual(unchanged, state)
        self.assertEqual(effects.output_mode, "preview")
        self.assertNotEqual(effects.action, "build")

    def test_current_requests_and_duplicate_receipts_are_idempotent(self):
        state = self.installed()
        for kind in ("request", "preparation_result", "installation_result"):
            unchanged, effects = self.transition(state, kind, "grade-a")
            self.assertEqual(unchanged, state)
            self.assertEqual(effects.output_mode, "current")
            self.assertIsNone(effects.action)

    def test_return_to_applied_settings_updates_preparation_demand(self):
        state, _ = self.transition(self.installed(), "gesture_begin")
        state, _ = self.transition(state, "request", "grade-b")
        state, effects = self.transition(state, "request", "grade-a")
        self.assertEqual(effects.output_mode, "current")
        self.assertEqual((effects.action, effects.signature), ("prepare", "grade-a"))

    def test_disposal_clears_lifecycle_and_only_requests_cleanup(self):
        states = (
            new(),
            new("grade-a", desired_preparation_signature="preparation-a"),
            self.installed(),
            new("grade-b", "grade-a", "preview", True,
                desired_preparation_signature="preparation-b"),
            new("grade-a", error="installation failed",
                desired_preparation_signature="preparation-a"),
        )
        for state in states:
            with self.subTest(state=state):
                disposed, effects = step(state, Event("dispose"))
                self.assertEqual(disposed, new())
                self.assertEqual(effects, Effects(action="dispose", affected_only=False))
                self.assertFalse(output_allowed(disposed))
                repeated, repeated_effects = step(disposed, Event("dispose"))
                self.assertEqual(repeated, disposed)
                self.assertEqual(repeated_effects, effects)

    def test_inspection_follows_live_output_and_reconciles_on_repeat(self):
        inspect = Event("inspection", affected_only=True)
        self.assertFalse(step(new(), inspect)[0].affected_only)
        state, effects = step(self.installed(), inspect)
        self.assertTrue(effects.affected_only)
        self.assertEqual(step(state, inspect), (state, effects))
        state, effects = step(state, Event("request", "grade-b"))
        self.assertTrue(effects.affected_only)
        state, effects = step(state, Event("installation_result", "grade-b"))
        self.assertTrue(effects.affected_only)
        for event in (Event("inspection"), Event("request"), Event("dispose"),
                      Event("installation_result", error="broken")):
            cleared, effects = step(state, event)
            self.assertFalse(cleared.affected_only)
            self.assertIs(effects.affected_only, False)

    def test_deferred_inspection_rechecks_demand_and_live_output(self):
        self.assertEqual(inspection_action(True, False, True, True, True, False), "defer")
        self.assertIsNone(inspection_action(False, True, True, True, True, False))
        self.assertEqual(inspection_action(True, True, True, False, True, False), "restore")
        self.assertEqual(inspection_action(True, True, True, True, False, False), "restore")
        self.assertEqual(inspection_action(True, True, True, True, True, True), "defer")
        self.assertFalse(effective_bake(True, False, True))
        self.assertFalse(effective_bake(True, True, False))
        self.assertTrue(effective_bake(True, False, False))

    def test_verified_output_needs_a_reader_only_when_baked(self):
        def ordinary(*, baked, wrapped=False, observed=False, image=False,
                     color=None, alpha=None, shader=True):
            return selection_verified(
                baked, False, observed, True, wrapped, image, color, alpha, shader)

        self.assertTrue(ordinary(baked=False))
        self.assertFalse(ordinary(baked=False, observed=None))
        self.assertFalse(ordinary(baked=False, observed=True))
        self.assertFalse(ordinary(baked=True))
        self.assertFalse(ordinary(baked=True, wrapped=True, color=True, alpha=True))
        self.assertFalse(ordinary(baked=True, wrapped=True, image=True, color=True))
        self.assertTrue(ordinary(baked=True, wrapped=True, image=True, color=True, shader=False))
        self.assertTrue(ordinary(baked=True, wrapped=True, image=True, color=True, alpha=True))

    def test_correlated_late_receipts_cannot_restore_disposed_demand(self):
        state, _ = step(
            new("grade-a", "grade-a", "full", True,
                desired_preparation_signature="preparation-a"),
            Event("dispose"),
        )
        for kind in ("preparation_result", "installation_result"):
            for quality in ("preview", "full"):
                for error in (None, "late failure"):
                    with self.subTest(kind=kind, quality=quality, error=error):
                        unchanged, effects = step(state, Event(
                            kind, "grade-a", error, quality,
                            preparation_signature="preparation-a",
                        ))
                        self.assertEqual(unchanged, state)
                        self.assertFalse(output_allowed(unchanged))
                        self.assertIsNone(effects.action)
                        self.assertIsNone(effects.signature)
                        self.assertIsNone(effects.quality)
                        self.assertIsNone(effects.error)

        # Disposal withdraws demand; it does not introduce a permanent dead
        # state. A new owner lifecycle may explicitly request work again.
        requested, effects = self.transition(state, "request", "grade-b")
        self.assertEqual((effects.action, effects.signature), ("prepare", "grade-b"))
        prepared, effects = self.transition(requested, "preparation_result", "grade-b")
        self.assertEqual((effects.action, effects.signature), ("build", "grade-b"))
        installed, _ = self.transition(prepared, "installation_result", "grade-b")
        self.assertTrue(output_allowed(installed))

if __name__ == "__main__":
    unittest.main()
