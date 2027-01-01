import unittest

from color_tools.features.bake.policy.bake import (
    Effects, Event, State, bake_toggle_available, binding_policy, can_enqueue,
    new, output_policy, persist_source_invalidation, publish_image_validity,
    restored_source_stale, step,
)


class BakePolicyTests(unittest.TestCase):
    def test_request_start_publish_activate(self):
        state, effects = step(new(), Event("request", "a"))
        self.assertEqual((state.phase, effects.action), ("queued", "enqueue"))
        state, effects = step(state, Event("advance", current_signature="a"))
        self.assertEqual((state.phase, effects.action), ("queued", "prepare"))
        state, effects = step(state, Event("prepared", current_signature="a", successful=True))
        self.assertEqual((state.phase, effects.action), ("checking", "requeue"))
        state, effects = step(state, Event("freeze", current_signature="a", kernels_verified=True))
        self.assertEqual((state.phase, effects.action), ("freezing", "freeze"))
        state, effects = step(state, Event("frozen", current_signature="a", kernels_verified=True))
        self.assertEqual((state.phase, effects.action), ("frozen", "retain"))
        state, effects = step(state, Event("advance", current_signature="a"))
        self.assertEqual((state.phase, effects.action), ("running", "start"))
        state, effects = step(state, Event(
            "completed", current_signature="a", successful=True))
        self.assertEqual((state.phase, effects.action), ("ready", "queue_publication"))
        state, effects = step(state, Event("publish", current_signature="a"))
        self.assertEqual((state.phase, effects.action), ("publishing", "publish"))
        state, effects = step(state, Event(
            "published", current_signature="a", successful=True))
        self.assertEqual((state.phase, effects.action), ("activating", "activate"))
        state, effects = step(state, Event(
            "activated", current_signature="a", successful=True))
        self.assertEqual((state.phase, effects.action), ("terminal", "retire"))

    def test_activation_failure_authorizes_rollback(self):
        state, effects = step(State("activating", "a"), Event(
            "activated", current_signature="a", successful=False,
            error="activation failed"))
        self.assertEqual((state.phase, effects.action, effects.error),
                         ("restoring", "rollback", "activation failed"))
        self.assertEqual(step(state, Event("restored", successful=True)),
                         (State("terminal"), Effects("retire")))

    def test_partial_containment_is_retried_without_replaying_pixels(self):
        state, effects = step(State("restoring"), Event("restored"))
        self.assertEqual((state, effects), (State("containing"), Effects("contain")))
        for invalid, complete, blocked in ((False, True, True), (True, False, True),
                                           (True, True, False)):
            pending, effects = step(state, Event(
                "contained", image_invalid=invalid, inventory_complete=complete,
                readers_blocked=blocked))
            self.assertEqual((pending.phase, effects.action), ("containment_pending", "retry"))
            for kind in ("close", "publish", "activated", "restored", "invalidate"):
                self.assertEqual(step(pending, Event(kind)), (pending, Effects()))
            self.assertEqual(step(pending, Event("reset")),
                             (State("terminal"), Effects("discard")))
            self.assertEqual(step(pending, Event("retry_containment")),
                             (state, Effects("contain")))
        self.assertEqual(step(state, Event(
            "contained", image_invalid=True, inventory_complete=True, readers_blocked=True)),
            (State("terminal"), Effects("retire")))

    def test_schema_publication_requires_pack_and_metadata(self):
        self.assertFalse(publish_image_validity(False, True))
        self.assertFalse(publish_image_validity(True, False))
        self.assertTrue(publish_image_validity(True, True))

    def test_restored_receipt_requires_known_unchanged_inputs(self):
        self.assertFalse(restored_source_stale(True, False))
        self.assertTrue(restored_source_stale(True, True))
        self.assertTrue(restored_source_stale(None, False))
        self.assertTrue(restored_source_stale(False, False))

    def test_start_requires_a_current_frozen_request(self):
        for phase in ("idle", "running", "ready", "terminal"):
            state = State(phase, None if phase in ("idle", "terminal") else "a")
            self.assertEqual(step(state, Event("advance", current_signature="a")), (state, Effects()))
        self.assertEqual(step(State("queued", "a"), Event("advance", current_signature="a")),
                         (State("queued", "a"), Effects("prepare")))
        self.assertEqual(step(State("frozen", "a"), Event("advance", current_signature="b")),
                         (State("terminal"), Effects("discard")))

    def test_withdrawal_preserves_each_owners_obligations(self):
        for phase, expected in (
                ("queued", (State("terminal"), Effects("discard"))),
                ("checking", (State("terminal"), Effects("discard"))),
                ("freezing", (State("terminal"), Effects("discard"))),
                ("frozen", (State("terminal"), Effects("discard"))),
                ("ready", (State("terminal"), Effects("discard"))),
                ("running", (State("cancelling", "a"), Effects("cancel"))),
                ("pausing", (State("cancelling", "a"), Effects())),
                ("cancelling", (State("cancelling", "a"), Effects())),
                ("publishing", (State("publishing"), Effects())),
                ("activating", (State("activating"), Effects()))):
            state = State(phase, "a")
            with self.subTest(phase=phase):
                self.assertEqual(step(state, Event("close")), expected)
                for signature in (None, "b", "a"):
                    event = Event("invalidate", current_signature=signature)
                    self.assertEqual(step(state, event),
                                     (state, Effects()) if signature == "a" else expected)

    def test_edit_cancels_running_request(self):
        state = State("running", "a")
        state, effects = step(state, Event("invalidate", current_signature="b"))
        self.assertEqual(state.phase, "cancelling")
        self.assertEqual(state.signature, "a")
        self.assertEqual(effects, Effects("cancel"))
        state, effects = step(state, Event("cancelled"))
        self.assertEqual((state.phase, effects.action), ("terminal", "retire"))

    def test_stale_completion_is_discarded(self):
        state = State("running", "a")
        state, effects = step(state, Event(
            "completed", current_signature="b", successful=True))
        self.assertEqual((state.phase, effects.action), ("terminal", "discard"))

    def test_queue_is_bounded_and_serial(self):
        self.assertTrue(can_enqueue(0, False))
        self.assertTrue(can_enqueue(7, False))
        self.assertFalse(can_enqueue(8, False))
        self.assertFalse(can_enqueue(0, True))

    def test_toggle_off_selects_live_output(self):
        output = output_policy(False, True)
        self.assertEqual((output.mode, output.error), ("live", None))

    def test_valid_stale_bake_remains_selected(self):
        # Freshness is an adapter warning and does not enter output selection.
        output = output_policy(True, True)
        self.assertEqual((output.mode, output.error), ("baked", None))

    def test_source_invalidation_is_authorized_only_for_tracked_receipt(self):
        self.assertTrue(persist_source_invalidation(True, True))
        self.assertFalse(persist_source_invalidation(False, True))
        self.assertFalse(persist_source_invalidation(True, False))

    def test_invalid_selected_image_fails_closed(self):
        output = output_policy(True, False)
        self.assertEqual(output.mode, "error")
        self.assertIsNotNone(output.error)

    def test_toggle_requires_valid_image_and_live_kernel(self):
        self.assertTrue(bake_toggle_available(True))
        self.assertFalse(bake_toggle_available(False))
        self.assertFalse(bake_toggle_available(True, "live failed"))

    def test_manual_off_retains_valid_bake_binding(self):
        output = output_policy(False, True)
        self.assertEqual((output.mode, output.error), ("live", None))

    def test_shared_image_binding_requires_matching_route_and_valid_artifact(self):
        self.assertEqual(binding_policy("route", True, True, True).receipt_signature,
                         "route")
        self.assertIsNone(binding_policy("route", False, True, True).receipt_signature)
        self.assertIsNone(binding_policy("route", True, False, True).receipt_signature)
        self.assertIsNone(binding_policy("route", True, True, False).receipt_signature)


if __name__ == "__main__":
    unittest.main()
