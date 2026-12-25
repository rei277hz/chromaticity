"""Authorization at the destructive boundaries of Grade ownership conversion."""

from dataclasses import replace
import unittest

from color_tools.features.grade.policy.conversion import Effects, Event, State, new, step


class ConversionPolicyTests(unittest.TestCase):
    def test_candidate_receipts_are_required_before_migration_and_deletion(self):
        state, effect = step(new(), Event("begin"))
        self.assertEqual(effect, Effects("stage"))
        for phase, next_phase in (("stage", "migrate"), ("migrate", "remove")):
            receipt = Event(phase, source_present=True, settings_match=True, kernel_current=True,
                            output_bound=True, connections_match=True, animation_matches=True)
            for field in ("settings_match", "kernel_current", "output_bound",
                          "connections_match", "animation_matches", "failed"):
                with self.subTest(phase=phase, field=field):
                    invalid = replace(receipt, **{field: field == "failed"})
                    self.assertEqual(step(state, invalid), (State("restore"), Effects("restore")))
            for present in (False, None):
                self.assertEqual(step(state, replace(receipt, source_present=present)),
                                 (State("terminal"), Effects("block")))
            state, effect = step(state, receipt)
            self.assertEqual((state, effect), (State(next_phase), Effects(next_phase)))

    def test_native_absence_is_required_even_after_removal_raises(self):
        for failed in (False, True):
            for present, action in ((None, "block"), (True, "restore"), (False, "commit")):
                with self.subTest(failed=failed, present=present):
                    state, effects = step(State("remove"), Event("remove", present, failed))
                    self.assertEqual(effects.action, action)
                    self.assertEqual(state.phase, "restore" if present else "terminal")

    def test_rollback_requires_complete_readback_to_release_resources(self):
        receipt = Event("restore", True, restored=True)
        for incomplete in (replace(receipt, source_present=None),
                           replace(receipt, source_present=False),
                           replace(receipt, failed=True),
                           replace(receipt, restored=False)):
            self.assertEqual(step(State("restore"), incomplete),
                             (State("terminal"), Effects("block")))
        self.assertEqual(step(State("restore"), receipt),
                         (State("terminal"), Effects("release")))

    def test_late_and_unexpected_receipts_do_nothing(self):
        for state in (State("stage"), State("migrate"), State("restore"), State("terminal")):
            self.assertEqual(step(state, Event("remove", False)), (state, Effects()))
