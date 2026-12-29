"""Scalar lifecycle regressions and their actual coordinator consumers."""
import unittest
from unittest.mock import patch

from color_tools.features.interaction.policy import gesture as policy
from color_tools.features.interaction import runtime


class GestureDecisionTests(unittest.TestCase):
    def test_lost_observer_and_failed_replacement_cannot_resurrect_old_token(self):
        state, effects = policy.step(policy.State(5, 3, 5), policy.Event("lost", token=3))
        self.assertEqual((state, effects), (policy.State(5, None, 5), policy.Effects()))
        state, effects = policy.step(state, policy.Event("installed", token=5, success=False))
        self.assertEqual(state, policy.State(5))
        self.assertTrue(effects.report_failure)
        state, effects = policy.step(state, policy.Event("window_seen"))
        self.assertEqual((state, effects),
                         (policy.State(6, None, 6), policy.Effects(invoke_token=6)))

    def armed(self):
        state, _ = runtime.step(runtime.new(), runtime.Event(
            "press", window_id=1, undo_owner="adapter", targets=(runtime.Target(10, "before"),)))
        return state, runtime.current_gesture(state, 1)

    def test_coordinator_consumes_activation_and_release_permissions(self):
        state, token = self.armed()
        event = runtime.Event("activate", window_id=1, gesture_token=token)
        with patch.object(policy, "activation_allowed", return_value=False) as permission:
            self.assertEqual(runtime.step(state, event), (state, runtime.Effects()))
            permission.assert_called_once_with(token, token, "armed")
        state, _ = runtime.step(state, event)
        with patch.object(policy, "participant_finish", return_value=None) as permission:
            _, effects = runtime.step(state, runtime.Event(
                "finish", window_id=1, gesture_token=token,
                observed=(runtime.Target(10, "after"),)))
            self.assertEqual(effects, runtime.Effects())
            permission.assert_called_once_with("active", True, True, False)

    def test_coordinator_checkpoint_requires_scalar_permission(self):
        state, token = self.armed()
        with patch.object(policy, "manual_undo", return_value=False) as permission:
            _, effects = runtime.step(state, runtime.Event(
                "finish", window_id=1, gesture_token=token,
                observed=(runtime.Target(10, "after"),)))
            self.assertEqual(effects.actions, (runtime.Action("refresh", node_id=10),))
            self.assertIsNone(effects.undo_window)
            permission.assert_called_once_with("adapter", True, True)

    def test_changed_auto_key_target_authorizes_keyframe_effect(self):
        state, _ = runtime.step(runtime.new(), runtime.Event(
            "press", window_id=1, undo_owner="native",
            frame=6.25, targets=(runtime.Target(10, "before"),)))
        token = runtime.current_gesture(state, 1)
        state, _ = runtime.step(state, runtime.Event(
            "authored", window_id=1, gesture_token=token, node_id=10,
            edits=(("exposure", 0.5),)))
        _state, effects = runtime.step(state, runtime.Event(
            "finish", window_id=1, gesture_token=token,
            observed=(runtime.Target(10, "after"),)))
        self.assertEqual(effects.actions, (
            runtime.Action("keyframe", gesture_token=token, node_id=10, frame=6.25,
                           authored=(("exposure", 0.5),)),
            runtime.Action("refresh", node_id=10),
        ))

    def test_auto_key_uses_author_receipts_across_evaluation(self):
        target = runtime.Target(10, "before")
        state, _ = runtime.step(runtime.new(), runtime.Event(
            "press", window_id=1, frame=6.25, targets=(target,)))
        token = runtime.current_gesture(state, 1)

        def edit(channels, **kwargs):
            return runtime.step(state, runtime.Event(
                "authored", window_id=1, gesture_token=kwargs.pop("token", token),
                node_id=10, edits=channels, **kwargs))[0]

        def finish(observed):
            _, effects = runtime.step(state, runtime.Event(
                "finish", window_id=1, gesture_token=token,
                observed=(observed,), same_frame=False))
            return [action.authored for action in effects.actions if action.kind == "keyframe"]

        self.assertEqual(finish(runtime.Target(10, "evaluated")), [])
        state = edit((("exposure", .5), ("cr_spread", 5.0)))
        state = edit((("exposure", 1.5), ("cr_spread", None)))
        for kwargs in (dict(evaluating=True), dict(same_frame=False), dict(token=token - 1)):
            state = edit((("exposure", 4.0), ("yb_spread", 1.0)), **kwargs)
        self.assertEqual(finish(target), [(("exposure", 1.5),)])
        state = edit((("exposure", None),))
        self.assertEqual(finish(runtime.Target(10, "evaluated")), [])
        state = edit((("exposure", 2.0),), ambiguous=True)
        state = edit((("exposure", 3.0),))
        self.assertEqual(finish(target), [])
        _, effects = runtime.step(state, runtime.Event(
            "finish", window_id=1, gesture_token=token, observed=(target,)))
        self.assertEqual(effects.actions, (runtime.Action("report_keyframe_error", node_id=10),))

    def test_pending_callbacks_are_owned_by_gesture_until_consumed(self):
        state, _ = runtime.step(runtime.new(), runtime.Event("window_seen", window_id=1))
        observer = runtime.pending_observer(state, 1)
        state, _ = runtime.step(state, runtime.Event(
            "observer_install_result", window_id=1, token=observer, success=True))
        press = runtime.Event("press", window_id=1, token=observer,
                              targets=(runtime.Target(10, "before"),))
        for _ in range(100):
            state, effects = runtime.step(state, press)
            self.assertEqual(len(runtime.pending_callbacks(state)), 1)
            self.assertEqual(runtime.pending_callbacks(state), effects.actions)
        token = runtime.current_gesture(state, 1)
        stale = runtime.Event("handoff_due", window_id=1, token=observer, gesture_token=token - 1)
        self.assertEqual(runtime.step(state, stale), (state, runtime.Effects()))
        due = runtime.Event("handoff_due", window_id=1, token=observer, gesture_token=token)
        consumed, effects = runtime.step(state, due)
        self.assertEqual([a.kind for a in effects.actions], ["invoke_observer"])
        self.assertEqual(runtime.pending_callbacks(consumed), ())
        self.assertEqual(runtime.step(consumed, due), (consumed, runtime.Effects()))
        state, effects = runtime.step(state, runtime.Event(
            "finish_requested", window_id=1, token=observer, gesture_token=token))
        self.assertEqual(runtime.pending_callbacks(state), effects.actions)
        self.assertEqual(runtime.step(state, due), (state, runtime.Effects()))
        state, _ = runtime.step(state, runtime.Event(
            "finish_observed", window_id=1, gesture_token=token))
        self.assertEqual(runtime.pending_callbacks(state), ())

    def test_displaced_color_cancellation_and_finish_never_restore_or_key(self):
        state, _ = runtime.step(runtime.new(), runtime.Event(
            "press", window_id=1, undo_owner="adapter", frame=2., color_pair=True,
            targets=(runtime.Target(10, "original"),)))
        token = runtime.current_gesture(state, 1)
        state, _ = runtime.step(state, runtime.Event(
            "activate", window_id=1, gesture_token=token))
        state, _ = runtime.step(state, runtime.Event(
            "authored", window_id=1, gesture_token=token, node_id=10,
            edits=(("exposure", 0.5),)))
        for kind in ("cancel_color_pair", "finish"):
            after, effects = runtime.step(state, runtime.Event(
                kind, window_id=1, gesture_token=token, same_frame=False,
                observed=(runtime.Target(10, "evaluated"),)))
            self.assertIsNone(runtime.current_gesture(after, 1))
            self.assertEqual(effects, runtime.Effects((runtime.Action("node_release", node_id=10),)))

    def test_cancel_restores_pair_and_releases_without_keyframe_or_undo(self):
        state, _ = runtime.step(runtime.new(), runtime.Event(
            "press", window_id=1, undo_owner="adapter", frame=6.25,
            color_pair=True, targets=(runtime.Target(10, "before"),)))
        token = runtime.current_gesture(state, 1)
        state, _ = runtime.step(state, runtime.Event(
            "activate", window_id=1, gesture_token=token))
        moved, effects = runtime.step(state, runtime.Event(
            "edit_color_pair", window_id=1, gesture_token=token, color_values=(2.0, 0.5)))
        self.assertIs(moved, state)
        self.assertEqual(effects.actions, (
            runtime.Action("write_color_pair", gesture_token=token, color_values=(2.0, 0.5)),
        ))
        state, effects = runtime.step(state, runtime.Event(
            "cancel_color_pair", window_id=1, gesture_token=token,
            observed=(runtime.Target(10, "after"),)))
        self.assertEqual(effects.actions, (runtime.Action(
            "restore_color_pair", window_id=1, gesture_token=token),))
        self.assertTrue(runtime.active_for(state, 10))
        self.assertIsNone(effects.undo_window)
        state, effects = runtime.step(state, runtime.Event(
            "restore_result", window_id=1, gesture_token=token, success=True,
            observed=(runtime.Target(10, "before"),)))
        self.assertEqual(effects.actions, (
            runtime.Action("node_release", node_id=10),
        ))
        self.assertIsNone(effects.undo_window)
        self.assertIsNone(runtime.current_gesture(state, 1))

    def test_discard_pair_cancels_without_overwriting_destination_frame(self):
        state, _ = runtime.step(runtime.new(), runtime.Event(
            "press", window_id=1, undo_owner="adapter", color_pair=True,
            targets=(runtime.Target(10, "before"),)))
        token = runtime.current_gesture(state, 1)
        state, _ = runtime.step(state, runtime.Event(
            "activate", window_id=1, gesture_token=token))
        state, _ = runtime.step(state, runtime.Event(
            "edit_color_pair", window_id=1, gesture_token=token,
            color_values=(0.33, 0.44)))
        state, effects = runtime.step(state, runtime.Event(
            "discard_color_pair", window_id=1, gesture_token=token,
            observed=(runtime.Target(10, "after"),)))
        self.assertEqual(effects.actions, (runtime.Action("node_release", node_id=10),))
        self.assertIsNone(effects.undo_window)
        self.assertIsNone(runtime.current_gesture(state, 1))

    def test_delayed_native_cancel_cannot_restore_over_another_frame(self):
        state, _ = runtime.step(runtime.new(), runtime.Event(
            "press", window_id=1, frame=2., targets=(runtime.Target(10, "original"),)))
        token = runtime.current_gesture(state, 1)
        state, _ = runtime.step(state, runtime.Event(
            "activate", window_id=1, gesture_token=token))
        state, _ = runtime.step(state, runtime.Event(
            "finish_requested", window_id=1, gesture_token=token, cancelled=True))
        self.assertEqual(runtime.cancellation(state, 1), "deferred")
        for kind in ("finish_observed", "window_gone"):
            after, effects = runtime.step(state, runtime.Event(
                kind, window_id=1, gesture_token=token, same_frame=False,
                observed=(runtime.Target(10, "destination"),)))
            self.assertEqual(effects, runtime.Effects((runtime.Action("node_release", node_id=10),)))
            self.assertIsNone(runtime.current_gesture(after, 1))

    def test_retry_on_another_frame_releases_without_writing(self):
        state, _ = runtime.step(runtime.new(), runtime.Event(
            "press", window_id=1, undo_owner="adapter", color_pair=True,
            targets=(runtime.Target(10, "original"),), frame=2.0))
        token = runtime.current_gesture(state, 1)
        for kind in ("activate", "cancel_color_pair", "restore_result"):
            state, _ = runtime.step(state, runtime.Event(kind, window_id=1, gesture_token=token))
        self.assertEqual(runtime.cancellation(state, 1), "retry")
        state, effects = runtime.step(state, runtime.Event(
            "retry_restore", window_id=1, gesture_token=token, same_frame=False,
            observed=(runtime.Target(10, "destination"),)))
        self.assertEqual(effects, runtime.Effects((runtime.Action("node_release", node_id=10),)))
        self.assertIsNone(runtime.current_gesture(state, 1))

    def test_cancel_native_warp_restores_only_the_matching_gesture(self):
        state, _ = runtime.step(runtime.new(), runtime.Event(
            "press", window_id=1, undo_owner="native", frame=6.25,
            targets=(runtime.Target(10, "before"),)))
        token = runtime.current_gesture(state, 1)
        state, _ = runtime.step(state, runtime.Event(
            "activate", window_id=1, gesture_token=token))
        event = runtime.Event("cancel_native_warp", window_id=1, gesture_token=token,
                              observed=(runtime.Target(10, "after"),))
        self.assertEqual(runtime.step(state, runtime.Event(
            "cancel_native_warp", window_id=1, gesture_token=token + 1)), (state, runtime.Effects()))
        restoring, effects = runtime.step(state, event)
        self.assertEqual(effects.actions, (runtime.Action(
            "restore_native_warp", window_id=1, gesture_token=token),))
        self.assertTrue(runtime.active_for(restoring, 10))
        finished, effects = runtime.step(restoring, runtime.Event(
            "restore_result", window_id=1, gesture_token=token, success=True,
            observed=(runtime.Target(10, "after"),)))
        self.assertIsNone(runtime.current_gesture(finished, 1))
        self.assertEqual(effects, runtime.Effects((
            runtime.Action("node_release", node_id=10),
        )))
        self.assertEqual(runtime.step(finished, event), (finished, runtime.Effects()))

    def test_native_observation_cannot_finish_color_edit(self):
        state, _ = runtime.step(runtime.new(), runtime.Event("window_seen", window_id=1))
        pending = runtime.pending_observer(state, 1)
        state, _ = runtime.step(state, runtime.Event(
            "press", window_id=1, undo_owner="adapter", color_pair=True,
            targets=(runtime.Target(10, "before"),)))
        token = runtime.current_gesture(state, 1)
        state, _ = runtime.step(state, runtime.Event(
            "activate", window_id=1, gesture_token=token))
        state, effects = runtime.step(state, runtime.Event(
            "observer_install_result", window_id=1, token=pending,
            success=True, gesture_token=token, latest="finish"))
        self.assertEqual(effects, runtime.Effects())
        for kind in ("press", "finish_requested"):
            self.assertEqual(runtime.step(state, runtime.Event(
                kind, window_id=1, token=pending, gesture_token=token,
            )), (state, runtime.Effects()))
        state, effects = runtime.step(state, runtime.Event(
            "window_gone", window_id=1, observed=(runtime.Target(10, "after"),)))
        self.assertEqual(effects.actions, (runtime.Action(
            "restore_color_pair", window_id=1, gesture_token=token),))
        state, effects = runtime.step(state, runtime.Event(
            "restore_result", window_id=1, gesture_token=token, owner_gone=True,
            observed=(runtime.Target(10, "after"),)))
        self.assertEqual(effects.actions, (
            runtime.Action("node_release", node_id=10),
        ))
        self.assertIsNone(effects.undo_window)


if __name__ == "__main__":
    unittest.main()
