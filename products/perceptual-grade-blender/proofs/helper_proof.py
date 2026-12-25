from typing import Optional

from invariant_spec import (
    machine,
    invariant,
    contract,
    ensures,
    claim,
    assume,
    mutation,
    change,
)
from src.policy.helper import (
    State,
    Event,
    Effects,
    new,
    admitting,
    close_problem,
    _shutdown,
    _cancelled,
    successor,
    dispatch_allowed,
    step,
)


machine(State, Event, step, initializers=(new,))


@invariant
def ready_has_passed_probe(state: State) -> bool:
    return state.phase != "ready" or (state.probe_id is None and not state.close_requested)


@invariant
def starting_has_queued_probe(state: State) -> bool:
    return state.phase != "starting" or (
        state.probe_id is not None and state.active_id is None and not state.close_requested
    )


@invariant
def probing_occupies_slot(state: State) -> bool:
    return state.phase != "probing" or (
        state.probe_id is not None
        and state.active_id == state.probe_id
        and not state.close_requested
    )


@invariant
def at_most_one_owned_job_identity(state: State) -> bool:
    return state.probe_id is None or state.active_id is None or state.probe_id == state.active_id


@invariant
def retired_work_has_no_ids(state: State) -> bool:
    return state.phase not in ("stopped", "retiring", "failed", "closed") or (
        state.probe_id is None and state.active_id is None
    )


@invariant
def closed_requested(state: State) -> bool:
    return state.phase != "closed" or state.close_requested


@invariant
def running_phases_have_no_error(state: State) -> bool:
    return state.phase not in ("starting", "probing", "ready") or state.error is None


@contract(new)
def new_contract(result: State) -> None:
    ensures(result == State("stopped", None, None, None))


@claim
def ready_requires_successful_probe(state: State, event: Event) -> None:
    assume(ready_has_passed_probe(state))
    assume(starting_has_queued_probe(state))
    assume(probing_occupies_slot(state))
    assume(retired_work_has_no_ids(state))
    assume(closed_requested(state))
    assume(running_phases_have_no_error(state))
    out = step(state, event)
    assert (
        out[0].phase != "ready"
        or state.phase == "ready"
        or (
            state.phase == "probing"
            and event.kind == "probe_result"
            and event.success
            and event.job_id == state.probe_id
            and event.job_id == state.active_id
        )
    )


@claim
def cancelled_probe_withdraws_startup() -> None:
    out = step(State("probing", 7, 7, None), Event("cancelled", job_id=7, transport="channel"))
    assert (
        out[0].phase == "stopping"
        and out[0].close_requested
        and out[0].active_id == 7
        and out[1].deadline_stage == "stopping"
        and out[1].send_shutdown
        and not out[1].cleanup
    )


@claim
def cancel_before_hello_waits_for_exit() -> None:
    out = step(State("starting", 7, None, None), Event("cancel", job_id=7))
    assert (
        out[0].phase == "terminating"
        and out[0].probe_id == 7
        and out[0].close_requested
        and out[1].deadline_stage == "terminating"
        and out[1].terminate
        and not out[1].cleanup
    )


@claim
def late_probe_success_cannot_revive_cancelled_helper() -> None:
    late = step(State("stopping", 7, 7, None, True), Event("probe_result", job_id=7, success=True))
    assert late == (State("stopping", 7, 7, None, True), Effects())


@claim
def stale_job_receipt_is_ignored(state: State, event: Event) -> None:
    assume(ready_has_passed_probe(state))
    assume(starting_has_queued_probe(state))
    assume(probing_occupies_slot(state))
    assume(retired_work_has_no_ids(state))
    assume(closed_requested(state))
    assume(event.kind == "result")
    assume(state.phase == "ready")
    assume(state.active_id is not None)
    assume(event.job_id is not None)
    assume(event.job_id != state.active_id)
    assume(running_phases_have_no_error(state))
    out = step(state, event)
    assert out == (state, Effects())


@claim
def terminal_poll_never_touches_transport(state: State, event: Event) -> None:
    assume(ready_has_passed_probe(state))
    assume(starting_has_queued_probe(state))
    assume(probing_occupies_slot(state))
    assume(retired_work_has_no_ids(state))
    assume(closed_requested(state))
    assume(state.phase in ("retiring", "failed", "closed"))
    assume(event.kind == "poll")
    assume(running_phases_have_no_error(state))
    out = step(state, event)
    assert out == (state, Effects())


@claim
def shutdown_does_not_cleanup_live_process() -> None:
    out = step(State("ready", None, 8, None), Event("shutdown", transport="channel"))
    assert (
        out[0].phase == "stopping"
        and out[1].deadline_stage == "stopping"
        and out[1].send_shutdown
        and not out[1].cleanup
    )


@claim
def exit_authorizes_failure_and_cleanup() -> None:
    out = step(
        State("terminating", None, 8, "original"), Event("exited", error="later", exit_code=23)
    )
    assert (
        out[0] == State("retiring", None, None, "original")
        and out[1].clear_deadline
        and out[1].publish_kind == "failure"
        and out[1].publish_id == 8
        and out[1].publish_error == "original"
        and out[1].queue_kind == "fail"
        and out[1].queue_error == "original"
        and out[1].cleanup
    )


@claim
def cleanup_failure_retains_owner_and_error() -> None:
    out = step(State("retiring", None, None, "original"), Event("cleanup_result", error="cleanup"))
    assert out == (State("retiring", None, None, "original"), Effects())


@claim
def shutdown_fences_admission(state: State) -> None:
    assume(ready_has_passed_probe(state))
    assume(starting_has_queued_probe(state))
    assume(probing_occupies_slot(state))
    assume(retired_work_has_no_ids(state))
    assume(closed_requested(state))
    assume(running_phases_have_no_error(state))
    out = step(state, Event("shutdown", transport="channel"))
    assert not admitting(out[0]) and out[0].close_requested


@claim
def cancel_request_retains_active_slot() -> None:
    out = step(State("ready", None, 8, None), Event("cancel", job_id=8))
    assert (
        out[0] == State("ready", None, 8, None)
        and out[1].send_cancel_id == 8
        and out[1].publish_kind is None
    )


@claim
def cancel_acknowledgement_dispatches_successor() -> None:
    out = step(State("ready", None, 8, None), Event("cancelled", job_id=8, next_id=9))
    assert (
        out[0].active_id == 9
        and out[1].publish_kind == "cancelled"
        and out[1].publish_id == 8
        and out[1].dispatch_id == 9
    )


@claim
def stale_stage_timeout_has_no_effects(state: State, event: Event) -> None:
    assume(ready_has_passed_probe(state))
    assume(starting_has_queued_probe(state))
    assume(probing_occupies_slot(state))
    assume(retired_work_has_no_ids(state))
    assume(closed_requested(state))
    assume(event.kind == "timeout")
    assume(event.stage != state.phase)
    assume(running_phases_have_no_error(state))
    out = step(state, event)
    assert out == (state, Effects())


@claim
def stopping_timeout_requests_termination() -> None:
    out = step(State("stopping", None, 8, None, True), Event("timeout", stage="stopping"))
    assert (
        out[0].phase == "terminating"
        and out[0].active_id == 8
        and out[1].deadline_stage == "terminating"
        and out[1].terminate
    )


@claim
def terminating_timeout_requests_kill() -> None:
    out = step(State("terminating", None, 8, "failed", True), Event("timeout", stage="terminating"))
    assert (
        out[0].phase == "killing"
        and out[0].active_id == 8
        and out[1].deadline_stage == "killing"
        and out[1].kill
    )


@claim
def killing_timeout_marks_unretired() -> None:
    out = step(State("killing", None, 8, "failed", True), Event("timeout", stage="killing"))
    assert (
        out[0].phase == "unretired"
        and out[0].active_id == 8
        and out[1].clear_deadline
        and close_problem(out[0]) is not None
    )


@claim
def duplicate_exit_does_not_republish(state: State) -> None:
    assume(ready_has_passed_probe(state))
    assume(starting_has_queued_probe(state))
    assume(probing_occupies_slot(state))
    assume(retired_work_has_no_ids(state))
    assume(closed_requested(state))
    assume(state.phase in ("retiring", "failed", "closed"))
    assume(running_phases_have_no_error(state))
    out = step(state, Event("exited"))
    assert out == (state, Effects())


@claim
def repeated_shutdown_preserves_stage_deadline(state: State) -> None:
    assume(ready_has_passed_probe(state))
    assume(starting_has_queued_probe(state))
    assume(probing_occupies_slot(state))
    assume(retired_work_has_no_ids(state))
    assume(closed_requested(state))
    assume(state.phase in ("stopping", "terminating", "killing", "unretired"))
    assume(state.close_requested)
    assume(running_phases_have_no_error(state))
    out = step(state, Event("shutdown"))
    assert out == (state, Effects())


@claim
def first_causal_error_is_preserved(state: State, event: Event) -> None:
    assume(ready_has_passed_probe(state))
    assume(starting_has_queued_probe(state))
    assume(probing_occupies_slot(state))
    assume(retired_work_has_no_ids(state))
    assume(closed_requested(state))
    assume(running_phases_have_no_error(state))
    assume(state.error is not None)
    assume(event.kind != "launch")
    out = step(state, event)
    assert out[0].error == state.error


@claim
def successful_probe_admits_work_with_idle_slot(next_id: Optional[int]) -> None:
    out = step(
        State("probing", 1, 1, None), Event("probe_result", job_id=1, success=True, next_id=next_id)
    )
    assert (
        out[0] == State("ready", None, None, None)
        and admitting(out[0])
        and out[1] == Effects(publish_kind="result", publish_id=1)
    )


@claim
def cancelled_startup_exit_publishes_cancellation() -> None:
    out = step(
        State("terminating", 1, 1, None, True), Event("exited", exit_code=-15, error="signal")
    )
    assert (
        out[0].phase == "retiring"
        and out[0].error is None
        and out[1].publish_kind == "cancelled"
        and out[1].publish_id == 1
        and out[1].queue_kind == "cancel"
        and out[1].cleanup
    )


@claim
def startup_exit_publishes_probe_failure() -> None:
    out = step(State("starting", 7, None, None), Event("exited", error="worker exited"))
    assert (
        out[0].phase == "retiring"
        and out[0].error == "worker exited"
        and out[1].publish_kind == "failure"
        and out[1].publish_id == 7
        and out[1].publish_error == "worker exited"
        and out[1].queue_kind == "fail"
        and out[1].cleanup
    )


@mutation(_cancelled, detects=(cancelled_probe_withdraws_startup,))
def cancelled_probe_becomes_ready(state: State, event: Event) -> None:
    change(_shutdown(state, event.transport), to=(State("ready", None, None, None), Effects()))


@mutation(step, detects=(terminal_poll_never_touches_transport,))
def poll_after_terminal_cleanup(state: State) -> None:
    change(state.phase in ("stopped", "retiring", "failed", "closed"), to=False)


@mutation(_shutdown, detects=(shutdown_does_not_cleanup_live_process,))
def cleanup_before_physical_exit() -> None:
    change(
        Effects(deadline_stage="stopping", send_shutdown=True),
        to=Effects(deadline_stage="stopping", cleanup=True),
    )


@claim
def queue_selection_skips_finishing_and_retired_jobs(
    active: int, candidate: int, earlier: Optional[int], queued: bool
) -> None:
    selected = successor(active, earlier, candidate, queued)
    assert selected == (
        candidate if earlier is None and queued and candidate != active else earlier
    )


@claim
def completion_hands_off_only_to_selected_job(active: int, next_job: int, later: int) -> None:
    assume(active != next_job)
    first = successor(active, None, active, True)
    selected = successor(active, first, next_job, True)
    retained = successor(active, selected, later, True)
    state = State("ready", None, active, None)
    after, action = step(state, Event("result", active, next_id=retained))
    assert action.publish_id == active and action.dispatch_id == next_job
    assert dispatch_allowed(after, next_job, True)
    assert not dispatch_allowed(after, active, True)


@claim
def delayed_dispatch_requires_current_waiter(state: State, job: int, queued: bool) -> None:
    assert dispatch_allowed(state, job, queued) == (
        state.active_id == job and queued and state.phase in ("probing", "ready")
    )


@mutation(successor, detects=(queue_selection_skips_finishing_and_retired_jobs,))
def requeue_finishing_owner(active: Optional[int], candidate: int) -> None:
    change(candidate == active, to=False)


@mutation(dispatch_allowed, detects=(delayed_dispatch_requires_current_waiter,))
def send_superseded_job(state: State, identity: int) -> None:
    change(state.active_id == identity, to=True)
