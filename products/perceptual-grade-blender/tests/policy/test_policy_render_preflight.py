import unittest

from policy.render_preflight import Effects, Event, State, TicketEvent, new, step, ticket_effect


class RenderPreflightPolicyTests(unittest.TestCase):
    def setUp(self):
        self.scene_identity = 20
        self.frame = 17
        self.subframe = "0x0.0p+0"
        self.waiting = new(self.scene_identity, self.frame, self.subframe)

    def test_only_matching_exact_publication_releases(self):
        state, effects = step(self.waiting, Event(
            "published", scene_identity=self.scene_identity,
            frame=self.frame, subframe=self.subframe,
            signature="grade-17", published_signature="grade-17", inventory_complete=True,
            bindings_verified=True,
        ))
        self.assertEqual(state, State(
            "released", self.scene_identity, self.frame, self.subframe,
        ))
        self.assertEqual(effects, Effects("release"))

    def test_matching_metadata_cannot_replace_current_binding_evidence(self):
        state, effects = step(self.waiting, Event(
            "published", self.scene_identity, self.frame, self.subframe,
            signature="grade-17", published_signature="grade-17", inventory_complete=True,
        ))
        self.assertEqual(state.phase, "failed")
        self.assertEqual(effects, Effects("fail"))
        self.assertIn("bindings", state.error)

    def test_matching_partial_inventories_are_insufficient(self):
        state, effects = step(self.waiting, Event(
            "published", self.scene_identity, self.frame, self.subframe,
            signature="partial", published_signature="partial",
        ))
        self.assertEqual(state.phase, "failed")
        self.assertEqual(effects.action, "fail")
        self.assertIn("inventory", state.error)

    def test_observed_scene_frame_or_subframe_mismatch_fails_closed(self):
        for event in (
            Event("published", signature="grade-17",
                  published_signature="grade-17", inventory_complete=True),
            Event("published", scene_identity=21, frame=self.frame,
                  subframe=self.subframe, signature="grade-17",
                  published_signature="grade-17", inventory_complete=True),
            Event("published", scene_identity=self.scene_identity,
                  frame=18, subframe=self.subframe, signature="grade-18",
                  published_signature="grade-18", inventory_complete=True),
            Event("published", scene_identity=self.scene_identity,
                  frame=self.frame, subframe="0x1.0p-1",
                  signature="grade-17", published_signature="grade-17", inventory_complete=True),
        ):
            state, effects = step(self.waiting, event)
            self.assertEqual(state.phase, "failed")
            self.assertEqual(effects.action, "fail")

    def test_unpublished_signature_and_explicit_failure_fail_closed(self):
        for event in (
            Event("published", scene_identity=self.scene_identity,
                  frame=self.frame, subframe=self.subframe,
                  signature="grade-17", published_signature="old-grade", inventory_complete=True),
            Event("failed", error="publish failed"),
        ):
            state, effects = step(self.waiting, event)
            self.assertEqual(state.phase, "failed")
            self.assertEqual(effects.action, "fail")

    def test_terminal_receipts_are_inert(self):
        released = State("released", self.scene_identity, self.frame, self.subframe)
        self.assertEqual(step(released, Event(
            "failed", error="late failure",
        )), (released, Effects()))

    def test_diagnostic_priority_and_first_terminal_failure(self):
        invalid = Event("published", error="late publication")
        failed, effect = step(self.waiting, invalid)
        self.assertEqual(effect, Effects("fail"))
        self.assertIn("inventory", failed.error)
        self.assertEqual(step(failed, Event("failed", error="later")), (failed, Effects()))
        changed, _ = step(self.waiting, Event(
            "published", inventory_complete=True, error="late publication"))
        self.assertIn("observation changed", changed.error)
        explicit, _ = step(self.waiting, Event(
            "published", self.scene_identity, self.frame, self.subframe,
            error="explicit failure", inventory_complete=True))
        self.assertEqual(explicit.error, "explicit failure")

    def test_admission_and_deferral_are_exclusive(self):
        def action(kind, **kwargs):
            return ticket_effect(self.waiting, TicketEvent(kind, "active", 9, 9, **kwargs)).action

        self.assertEqual(action("enter"), "enter")
        self.assertIsNone(action("enter", blocked=True))
        self.assertIsNone(action("publish"))
        self.assertEqual(action("publish", entered=True), "publish")
        self.assertIsNone(action("publish", entered=True, delivered=True))
        self.assertIsNone(action("defer"))
        self.assertEqual(action("defer", worker=True, blocked=True), "requeue")
        self.assertIsNone(action("defer", worker=True, entered=True))
        self.assertIsNone(action("defer", worker=True, invalidated=True))

    def test_failure_delivery_orders_live_revocation_and_spares_replacements(self):
        failed, _ = step(self.waiting, Event("failed", error="kernel failed"))

        def finish(epoch, **kwargs):
            return ticket_effect(failed, TicketEvent("finish", "active", 9, epoch, **kwargs)).action

        self.assertEqual(finish(9), "revoke")
        self.assertEqual(finish(9, failure_handled=True), "deliver")
        self.assertEqual(finish(9, invalidated=True), "deliver")
        self.assertEqual(finish(10), "deliver")
        self.assertIsNone(finish(9, delivered=True))
        self.assertEqual(ticket_effect(failed, TicketEvent("cancel", "active", 9, 9)),
                         Effects("detach"))
        self.assertEqual(ticket_effect(failed, TicketEvent("cancel", "active", 9, 10)), Effects())
        self.assertEqual(ticket_effect(failed, TicketEvent("finish", None, 9, 9)), Effects())


if __name__ == "__main__":
    unittest.main()
