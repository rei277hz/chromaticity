"""Host-free safety traces for helper process and cleanup ownership."""

import unittest

from policy import helper as policy
from policy.helper import Action


def transition(state, kind, **values):
    return policy.step(state, policy.Event(kind, **values))


class HelperPolicyTests(unittest.TestCase):
    def probing(self):
        state, _effects = transition(policy.new(), "launch", job_id=1)
        state, _effects = transition(state, "hello")
        return state

    def ready(self):
        state, _effects = transition(self.probing(), "probe_result", job_id=1, success=True)
        return state

    def test_successful_probe_leaves_slot_idle_until_submission(self):
        state, effects = transition(self.probing(), "probe_result", job_id=1, success=True)
        self.assertEqual(state, policy.State("ready", None, None, None))
        self.assertEqual(effects, policy.Effects((Action("publish_result", 1),)))
        self.assertTrue(policy.admitting(state))
        state, effects = transition(state, "submit", job_id=2)
        self.assertEqual(policy.active_id(state), 2)
        self.assertEqual(effects, policy.Effects((Action("dispatch", 2),)))

    def test_ordinary_result_dispatches_queued_successor(self):
        state, _effects = transition(self.ready(), "submit", job_id=2)
        state, effects = transition(state, "result", job_id=2, next_id=3)
        self.assertEqual(policy.active_id(state), 3)
        self.assertEqual(effects.actions, (Action("publish_result", 2), Action("dispatch", 3)))

    def test_cancelled_probe_cannot_admit_work_or_accept_late_success(self):
        for kind in ("cancel", "cancelled"):
            with self.subTest(kind=kind):
                state, effects = transition(self.probing(), kind, job_id=1,
                                            transport="channel")
                self.assertEqual(state.phase, "stopping")
                self.assertFalse(policy.admitting(state))
                self.assertEqual(effects.actions, (
                    Action("deadline", stage="stopping"), Action("send_shutdown"),
                ))
                late = transition(state, "probe_result", job_id=1, success=True)
                self.assertEqual(late, (state, policy.Effects()))
                self.assertEqual(transition(state, "submit", job_id=2),
                                 (state, policy.Effects()))

    def test_cancel_before_hello_retains_probe_until_exit(self):
        state, _ = transition(policy.new(), "launch", job_id=1)
        state, effects = transition(state, "cancel", job_id=1)
        self.assertEqual(state.phase, "terminating")
        self.assertEqual(state.owner_id, 1)
        self.assertIsNone(policy.active_id(state))
        self.assertEqual(effects.actions, (
            Action("deadline", stage="terminating"), Action("terminate"),
        ))
        state, effects = transition(state, "exited", exit_code=-15, error="signal")
        self.assertEqual(state.phase, "retiring")
        self.assertEqual(effects.actions, (
            Action("clear_deadline"), Action("publish_cancelled", 1),
            Action("cancel_queued"), Action("cleanup"),
        ))
        self.assertIsNone(state.owner_id)
        self.assertIsNone(state.owner_role)

    def test_failure_is_published_before_cleanup_and_cannot_be_republished(self):
        state, _ = transition(self.ready(), "submit", job_id=2)
        state, _ = transition(state, "failure", error="worker failed")
        state, effects = transition(state, "exited", error="signal", exit_code=-15)
        self.assertEqual(effects.actions, (
            Action("clear_deadline"), Action("publish_failure", 2, "worker failed"),
            Action("fail_queued", error="worker failed"), Action("cleanup"),
        ))
        self.assertEqual(transition(state, "exited"), (state, policy.Effects()))
        state, effects = transition(state, "cleanup_result", error="unlink failed")
        self.assertEqual(state.phase, "retiring")
        self.assertEqual(state.error, "worker failed")
        self.assertEqual(effects, policy.Effects())
        self.assertEqual(transition(state, "poll", transport="channel"),
                         (state, policy.Effects()))
        state, effects = transition(state, "shutdown")
        self.assertEqual(effects.actions, (Action("cleanup"),))
        state, effects = transition(state, "cleanup_result", success=True)
        self.assertEqual(state.phase, "closed")
        self.assertEqual(state.error, "worker failed")
        self.assertEqual(transition(state, "cleanup_result", success=True),
                         (state, policy.Effects()))

    def test_normal_cancellation_keeps_slot_until_acknowledgement(self):
        state, _ = transition(self.ready(), "submit", job_id=2)
        cancelled, effects = transition(state, "cancel", job_id=2)
        self.assertEqual(cancelled, state)
        self.assertEqual(effects.actions, (Action("send_cancel", 2),))
        state, effects = transition(cancelled, "cancelled", job_id=2, next_id=3)
        self.assertEqual(policy.active_id(state), 3)
        self.assertEqual(effects.actions, (Action("publish_cancelled", 2), Action("dispatch", 3)))

    def test_terminal_phases_never_poll_any_transport(self):
        for phase in ("retiring", "failed", "closed"):
            state = policy.State(phase, None, None, "failure", phase == "closed")
            for transport in (None, "listener", "channel"):
                self.assertEqual(transition(state, "poll", transport=transport),
                                 (state, policy.Effects()))

    def test_shutdown_deadlines_advance_once_and_ignore_old_stages(self):
        state, effects = transition(self.ready(), "shutdown", transport="channel")
        self.assertEqual(state.phase, "stopping")
        self.assertEqual(transition(state, "shutdown"), (state, policy.Effects()))
        self.assertEqual(transition(state, "timeout", stage="starting"),
                         (state, policy.Effects()))
        state, effects = transition(state, "timeout", stage="stopping")
        self.assertEqual(state.phase, "terminating")
        self.assertEqual(effects.actions, (
            Action("deadline", stage="terminating"), Action("terminate"),
        ))
        state, effects = transition(state, "timeout", stage="terminating")
        self.assertEqual(state.phase, "killing")
        self.assertEqual(effects.actions, (
            Action("deadline", stage="killing"), Action("kill"),
        ))
        state, effects = transition(state, "timeout", stage="killing")
        self.assertEqual(state.phase, "unretired")
        self.assertEqual(effects.actions, (Action("clear_deadline"),))
        self.assertIsNotNone(policy.close_problem(state))
        self.assertEqual(transition(state, "shutdown"), (state, policy.Effects()))

    def test_exit_settles_each_owner_once_through_every_escalation_stage(self):
        queued, _ = transition(policy.new(), "launch", job_id=1)
        work, _ = transition(self.ready(), "submit", job_id=2)
        for owner, identity, active in ((queued, 1, None), (self.probing(), 1, 1), (work, 2, 2)):
            state, _ = transition(owner, "shutdown", transport="channel")
            for phase in ("stopping", "terminating", "killing", "unretired"):
                with self.subTest(owner=owner.phase, phase=phase):
                    self.assertEqual(state.phase, phase)
                    self.assertEqual(policy.active_id(state), active)
                    self.assertFalse(policy.dispatch_allowed(state, identity, True))
                    retired, effects = transition(state, "exited")
                    cancelled = phase == "stopping"
                    self.assertEqual(effects.actions, (
                        Action("clear_deadline"),
                        Action("publish_cancelled" if cancelled else "publish_failure",
                               identity, state.error),
                        Action("cancel_queued" if cancelled else "fail_queued", error=state.error),
                        Action("cleanup"),
                    ))
                    self.assertEqual(transition(retired, "exited"), (retired, policy.Effects()))
                    state, _ = transition(state, "timeout", stage=phase)

    def test_eof_is_only_ignored_during_process_shutdown(self):
        state, effects = transition(self.ready(), "eof", error="unexpected EOF")
        self.assertEqual(state.phase, "terminating")
        self.assertEqual(state.error, "unexpected EOF")
        self.assertEqual(transition(state, "eof", error="later"),
                         (state, policy.Effects()))

    def test_successful_hello_ends_startup_deadline(self):
        state, _ = transition(policy.new(), "launch", job_id=1)
        state, effects = transition(state, "hello")
        self.assertEqual(effects.actions, (Action("clear_deadline"), Action("dispatch", 1)))
        self.assertEqual(transition(state, "timeout", stage="starting"),
                         (state, policy.Effects()))

    def test_stale_job_receipts_cannot_mutate_lifecycle(self):
        probing = self.probing()
        self.assertEqual(transition(probing, "probe_result", job_id=2, success=True),
                         (probing, policy.Effects()))
        ready, _ = transition(self.ready(), "submit", job_id=2)
        for kind in ("preview", "result", "cancelled"):
            with self.subTest(kind=kind):
                self.assertEqual(transition(ready, kind, job_id=1, next_id=3),
                                 (ready, policy.Effects()))

    def test_launch_requires_stopped_phase(self):
        for state in (self.probing(), self.ready(),
                      policy.State("failed", None, None, "failure"),
                      policy.State("closed", None, None, None, True)):
            with self.subTest(phase=state.phase):
                self.assertEqual(transition(state, "launch", job_id=2),
                                 (state, policy.Effects()))


if __name__ == "__main__":
    unittest.main()
