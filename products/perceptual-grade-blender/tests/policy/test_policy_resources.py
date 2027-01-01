import unittest
from dataclasses import replace

from policy.resources import (
    Adoption, Effects, Event, Kernel, State, kernel_status, may_adopt, new_disposal,
    new_retirement, step,
)


class ResourcePolicyTests(unittest.TestCase):
    def test_adoption_requires_every_native_contract(self):
        valid = Adoption(True, True, True, True, True, 1, 42, True, 1, 42)
        self.assertTrue(may_adopt(valid))
        for field in ("owner_matches", "node_matches", "space_matches", "complete",
                      "image_valid", "image_agrees"):
            with self.subTest(field=field):
                self.assertFalse(may_adopt(replace(valid, **{field: False})))
        self.assertFalse(may_adopt(replace(valid, active=0)))
        self.assertFalse(may_adopt(replace(valid, generation=43)))
        self.assertFalse(may_adopt(replace(valid, expected_generation=None)))
        self.assertFalse(may_adopt(replace(valid, image_agrees=None)))
        self.assertTrue(may_adopt(Adoption(True, True, True, True, True, 0, 0)))

    def test_kernel_receipts_are_bound_to_settings_even_during_undo(self):
        active = Kernel(True, True, False, "graph", "full", "bank", "bank")
        self.assertEqual(kernel_status(active, "graph", "bank"), "current")
        for expected in (None, "other"):
            self.assertIsNone(kernel_status(active, "graph", expected, "graph", True))
        self.assertIsNone(kernel_status(replace(active, active_parameter=None), "graph", "bank"))
        self.assertIsNone(kernel_status(active, "new", "other"))
        self.assertEqual(kernel_status(active, "new", "other", restoring=True), "preview")
        self.assertEqual(kernel_status(active, "new", "other", "graph"), "preview")

    def test_stack_preview_never_qualifies_for_rendering(self):
        stack = Kernel(True, True, True, "stack", "preview")
        self.assertEqual(kernel_status(stack, "stack", "stack"), "preview")
        self.assertIsNone(kernel_status(stack, "new", "new", restoring=True))
        self.assertEqual(kernel_status(replace(stack, quality="full"), "stack", "stack"), "current")

    def test_disposal_fences_before_detaching_and_checks_fresh_users(self):
        state = new_disposal()
        for event, expected in ((Event(), "fence"),
                                (Event(), "detach"),
                                (Event(), "observe")):
            state, effects = step(state, event)
            self.assertEqual(effects.action, expected)
        state, effects = step(state, Event(live=True, owned=True, users=1))
        self.assertEqual((state, effects), (State("terminal"), Effects()))

    def test_retirement_requires_eviction_and_a_second_observation(self):
        state, _ = step(new_retirement(), Event())
        state, effects = step(state, Event(live=True, owned=True))
        self.assertEqual(effects.action, "evict")
        state, effects = step(state, Event())
        self.assertEqual(effects.action, "recheck")
        state, effects = step(state, Event(live=True, owned=True))
        self.assertEqual((state, effects), (State("terminal"), Effects("remove")))
        state, effects = step(state, Event())
        self.assertEqual((state, effects), (State("terminal"), Effects()))
        self.assertEqual(step(state, Event()), (state, Effects()))

    def test_changed_user_count_or_protection_cancels_removal(self):
        for observation in ({"users": 1}, {"protected": True}, {"owned": False},
                            {"retain_for_undo": True}):
            with self.subTest(observation=observation):
                fields = {"live": True, "owned": True, **observation}
                state, effects = step(State("recheck"), Event(**fields))
                self.assertEqual((state, effects), (State("terminal"), Effects()))

    def test_undo_retained_fallback_is_fake_user_protected(self):
        state, effects = step(State("observe"), Event(
            live=True, owned=True, retain_for_undo=True,
        ))
        self.assertEqual((state, effects), (State("terminal"), Effects("retain")))
        self.assertEqual(step(state, Event()), (State("terminal"), Effects()))
        self.assertEqual(step(state, Event(failed=True)), (State("terminal"), Effects()))

    def test_removed_wrapper_only_evicts_cache(self):
        state, effects = step(State("observe"), Event(live=False))
        self.assertEqual(effects.action, "evict")
        state, _ = step(state, Event())
        state, effects = step(state, Event(live=False))
        self.assertEqual((state, effects), (State("terminal"), Effects()))

    def test_fence_or_eviction_failure_prohibits_destructive_followup(self):
        for phase in ("fence", "evict", "observe", "recheck"):
            with self.subTest(phase=phase):
                state, effects = step(State(phase), Event(failed=True))
                self.assertEqual((state, effects), (State("terminal"), Effects()))

    def test_partial_detach_can_still_reclaim_an_unused_resource(self):
        state, effects = step(State("fence"), Event())
        self.assertEqual((state, effects), (new_retirement(), Effects("detach")))
        state, effects = step(state, Event(failed=True))
        self.assertEqual(effects.action, "observe")
        state, _ = step(state, Event(live=True, owned=True))
        state, _ = step(state, Event())
        state, _ = step(state, Event(live=True, owned=True))
        state, effects = step(state, Event(failed=True))
        self.assertEqual((state, effects), (State("terminal"), Effects()))


if __name__ == "__main__":
    unittest.main()
